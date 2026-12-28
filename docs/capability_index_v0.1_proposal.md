# Capability index v0.1: a proposal

28 December 2026. A draft to react to. Everything marked **built** is on the branch `feat/index-v0.1` and changes
nothing for existing users. Everything else is a plan. Times are marked **measured**, **projected** (one run's own speed
times the number of questions) or **estimated** (arithmetic).

## First: how should the two tiers be stored?

Both ways are built and tested, ask the same questions, and show you Standard and Complete.

| | A. New ids (`capability-index-v0.1`) | B. Stable ids (`capability-index-v0.1-stable-ids`) |
|---|---|---|
| You type and see | `--tier standard`, `--tier complete` | `--tier-name standard`, `--tier-name complete`, in any case. `--tier` takes the stored id |
| Stored and sent | `standard`, `complete` | `quick`, `standard`, as in every candidate |
| Cost in the Runner | two places still to change in the worker's job code, which takes batches for `quick` alone | built: two options, one for names and one for ids. The job code passes the one that cannot be confused |
| Cost on the Hub | match tiers between machines by their work; repair the comparison page | show the name from the definition |
| Mixed history | "standard" is 50 questions in v0.1 and 100 in `candidate.16`. The comparison page groups those two, wrongly, and separates runs that asked the same | an id keeps its meaning. A raw file or URL says `standard` where the page says Complete |
| A script of today that says `--tier standard`, once v0.1 is the default | on `feat/index-v0.1` as pushed it runs 160 questions in place of 416 and says nothing | refused before anything runs, with what to say instead. A guard on this branch covers A here too |
| A program that hands a saved tier id back | works, while the index is named | `standard` is refused, `quick` works. `plan --json` holds the exact words to hand back |

**Recommendation: B.** I proposed A; B costs less and cannot mix up two sets of stored results. Its one trap is that `standard` is a name
and an id at once. So `--tier standard` is refused there and names both choices, with what each asks. `plan` and `run` begin with the index, the
tier with its id, and the questions.
**Open:** under A, the Hub's comparison page groups runs by the stored tier name; a Hub prototype of B compares them rightly. How a Runner tells a
Hub which definitions it offers is built on the Runner's side (`feat/index-offered-definitions`), and the Hub does not read it yet: see [section 6](#6-the-index-by-default).
The one you do not choose is deleted before v0.1 is published. The rest of this page was written with A and holds for B, except where B is named.

## In short

1. **v0.1 is today's `candidate.16` under a public name.** It counts the same benchmarks, questions and limits. **Built.**
2. **Two tiers, Standard and Complete, and a list of Extras.** `full` goes away as a name. **Built.**
3. **A two-cell speed check with the pinned AIPerf,** the same on every machine. **Built** as a command, not yet part of a tier.
4. **Hosting questions get a report of their own,** mostly from tools that are already in the repo.
5. **`migrate` compares two versions and says what a saved run is still worth.** **Built.**
6. **The largest decision is yours:** should Complete stop at the same reply limit as Standard? Today it does not, and
   so a Standard run cannot grow into a Complete one.

## 1. Name and versions

**Recommendation.** `capability-index-v0.1` is `candidate.16`'s content with new tier names, one uncounted benchmark moved
out of a tier, and each benchmark's harness settings written down as data. It is a draft until you say it is published.

**How versions move from here:**

| Change | Version | Are results comparable? |
|---|---|---|
| Benchmarks, questions, reply limits, grading, roles or weights | 0.1 to 0.2 | Benchmark by benchmark, where nothing changed. The index is another number |
| Names, wording, time figures, what is an extra | 0.1 to 0.1.1 | Fully |

A file is never edited once published. That is already the rule for the candidates.

**How the draft is made.** `python3 scripts/make_capability_index_draft.py` writes it from `candidate.16`. With `--stable-ids`
it writes the second draft. Change the script, not the files: a test compares them. The scripts that made the candidates were never committed.

**What makes two results the same measurement** is already in the code, and holds no tier or index name:
`capability_index_batches.setup_of`. It is the model file, sampler, reply limits, context, harness, scoring version, server
build and customer. So a rename breaks nothing: a `candidate.16` quick run and a v0.1 Standard run already pool and
compare. A test holds that.

**Results stored under candidate names** stay as they are, under their own names. They are read with v0.1 and say
"asked under candidate.16".

**One trap, handled** (B does not have it between the candidates and v0.1). `standard` means 100 GPQA Diamond questions in `candidate.16` and 50 in v0.1. So a saved run's tier is
now found by what it asked, never by the word, and a folder of one is not continued as the other.

*Rejected:* calling it v1.0 (the definition itself lists what it cannot do yet); renaming inside `candidate.16` (stored
reports name that file's digest).

## 2. Tiers

| | Standard (was `quick`) | Complete (was `standard`) |
|---|---|---|
| GPQA Diamond | 50 | 100 |
| MMLU-Pro | 50 | 100 |
| IFBench | 30 | 90 |
| LiveCodeBench v6 | 30 | 90 |
| tau2 retail | not asked | 36 conversations |
| Index | an estimate: no tool use | whole |
| Good for | a first look, the ends of a field | comparing models |

**How long they take:**

| Machine and model | Standard | Complete |
|---|---|---|
| RTX 4090, seven models of up to 15B | 25 to 128 minutes, **measured** | 0.8 to 4.8 h for five of them, **projected**, without tau2 |
| RTX 4090, Spark 4B | 81 to 108 minutes, **measured** | about 8 h; the run was cut off, so **partly measured** |
| RTX 5090, Cascade 3 30B | not run | 6 h 20 min, **measured**, with 15 minutes of MRCR |
| Mac Studio M5 Max, Spark 4B | 3.5 h, **measured** at 4 at once | not run |
| MacBook Pro M1 Pro, LFM3 1.7B | 3.9 h, **measured** at 4 at once | 9.8 h without tau2, **projected** |

Two honest points. Complete is an overnight run on a Mac. And a Mac's default today is one question at a time; the times
above were set to 4 by hand. The work on `feat/index-one-queue` has to land before Standard is a fair default there.

**Should Complete stop at Standard's reply limit?** Standard stops at 32,768 tokens, Complete at 65,536. Two results with
different limits are not one measurement, so today every question is asked again. What the last step buys, from saved runs:

| | Time spent on 65,536 | Score at 32,768 | Score at 65,536 |
|---|---|---|---|
| Cascade 30B, four benchmarks | 109 of 288 minutes | index 61.6 (worked out) | index 65.7 |
| Spark 4B, GPQA Diamond | 89 of 252 minutes | 63% | 71% |

**Recommendation: one limit, 32,768, for both tiers,** and "longer replies" as an extra. Then Complete is Standard plus the
missing questions, and about a third shorter. The cost is real: models that think very long score a few points lower, and
the report says how many replies never finished. The prototype keeps today's limits, because this changes the measurement.

**Extras.** None of them moves the index. A person ticks them, or writes `--extras mrcr,scicode=20`:

| Extra | Answers | Seen to take | Needs |
|---|---|---|---|
| OpenAI MRCR, 24 / 48 / 98 | Can it find a passage in 16K to 32K tokens? | 24: 22 min (RTX 3090, 4B) | |
| BBEH mini, 23 / 115 | Hard puzzles | 23: 20 min (RTX 3090, 4B), at half of today's last limit | |
| SciCode, 6 / 20 problems | Research code | 6: 19 min (RTX 3090, 4B) | Docker |
| BFCL single-turn, 40 | Do tool calls work at all? | 3 min (RTX 3090, 4B) | |
| AutomationBench, 12 / 30 / 102 | Business tasks across apps | 12: 24 min (RTX 4090, 4B) | C++ compiler |
| Terminal-Bench 2.1 and 4.1 | Long agent tasks | not measured; hours | Linux, Docker |

MRCR was asked in today's standard tier and never counted. As an extra it costs nobody time by default.

**`full` goes.** It was three things: more questions (still there as `--batch 2`, `--batch 3`, pooled with the first), what it
only showed (now extras), and a name that promised more than anybody ran. No whole `full` run exists.

*Rejected:* keeping `full` as a third tier (nobody has finished one); putting tau2 in Standard (12 conversations say too
little, 36 took 48 to 77 minutes).

## 3. A speed check

**Recommendation.** One short run, the same two cells everywhere, **built** as `scripts/speed_grid.py run --model M --check`:

- the pinned, unmodified AIPerf 0.15.0 that the repo already has, with the repo's existing workload `contract-chat-30-8k-v1`;
- 8,192 tokens of context, **one request**, 18 requests; then **four at once**, 24 requests;
- prompts of about 5,000 to 6,600 tokens, replies of up to 256, thinking off, greedy.

It reports time to first token (median and 95th percentile), tokens a second for one stream, tokens a second for all together,
how fast it reads a prompt, and memory (on a Mac only what the server's log says it reserved). `runtime/speed_check/speed-check-v0.1.json` pins all of it, and the command refuses to
run if its code would ask anything else.

**Time.** RTX 4090: 16 cells of this kind, half of them with longer prompts, took 11 minutes, **measured**, so two take about 2. A Mac: **not measured.** It reads
about 160,000 tokens and writes at most 11,000, so about 5 minutes at 1,000 read and 50 written a second, and 15 or more at 200.

**Standard and Complete should include it, first in the run,** so a person sees something true about their machine within minutes.
It gets its own section and never touches the index. If a slow machine would need more than 15 minutes, it asks and offers to skip.

**It is not the speed an index run records.** That one is tokens over time with the model's own sampler, long thinking replies and
as many at once as memory allows. It answers "how long will this benchmark take", and differs between machines by design.
Show it as "speed during this run" and never beside the check in one column.

*Left to do:* the grid is a script and not in the installed package; the index run has to start it; the Hub has to read its report.

## 4. Hosting questions

A third report, "How to run it here": capability says how good the model file is, speed how fast this machine runs it, hosting what
a setting costs. One table for each question, one recommended setting on top.

| Question | Vary | Measure | With | Time |
|---|---|---|---|---|
| How much context? | 8K, 32K, the model's limit | fits or not, memory, time to first token | `speed_grid.py` | 4090: about 11 min for a small and a full grid together, **measured** |
| How many at once? | 1, 2, 4, 8 | speed for each and for all | the same grid | included above |
| KV cache in 8 or 4 bits? | f16, q8_0, q4_0 | memory and speed; **and answers, because it can change them** | `endpoint-performance` and `setup_effects.py --kv-cache` | answers: about 12 min a setting on a 4090, 37 on an M1 Pro, **from the quant ladder**; no run with a quantized cache exists |
| Which quant of the model? | Q8, Q4, Q3 | answers on the same questions, file size, speed | `setup_effects.py` | the same |
| Thinking on or off? | the switch | answers and time | the index's own benchmarks, asked twice | twice a Standard run, **estimated** |
| Which engine? | llama.cpp, vLLM | speed, then answers | `endpoint-performance` starts both | not measured on one file; see below |

What we know, so that nobody is promised more:

- **Context and number at once change speed and memory, not what is asked.** On a 4090 with a 4B model: one request at 8K got 217
  tokens a second, eight got 45 each and 295 together. At 32K: 185, and 20 each, 123 together.
- **On a Mac, more at once stops helping early:** 247 tokens a second at 4, 352 at 8, 302 at 16 (M5 Max, 4B model). So the answer is
  measured for each machine and never copied from another.
- **Above 32K we can say "it fits", not "how fast".** The longest pinned load fills 32K. `docs/speed_grid.md` says what a longer one needs.
- **A small loss cannot be seen cheaply.** Telling a 2-point loss needs about 3,000 paired questions. A quick check finds a
  collapse (Q2 lost 31 points), and says "not enough questions to tell" for a small one. That sentence is the right answer.
- **KV cache quantization should be tested on long prompts too,** where it would hurt first. The experiment is written down in
  `docs/kv_cache_precision.md` and has not been run. It is the best next use of an idle machine.
- **vLLM needs other files than llama.cpp,** so today such a comparison is two quantizations as much as two engines.

**In the interface:** three choices under one heading, "What do you want to know?": *How good is it?* (Standard, Complete, Extras),
*How fast is it here?* (the check), *How should I run it?* (hosting). Each can be run alone.

*Rejected:* one blended score with speed in it; sweeping every combination (a full cross of the settings above is days).

## 5. Moving between versions

**The diff is computed.** `migrate --from A --to B` says for every benchmark: the same, changed and in what, added, removed, moved
between tiers, or counted where it was only shown. It says for every tier whether its index is the same number.

**A gap it found.** `candidate.15` changed what tau2 retail sends of the model's own reasoning. The file says so in prose only, so
no program can see it. `migrate` says "described in other words" there and does not call it the same. v0.1 closes the gap: each
benchmark has `asked_with` (harness lock, scoring version, earlier reasoning), and a test fails when the lane does something else.

**What a stored run is worth.** Each result either carries over (`pool` would take the two together) or is shown with what differs.
Nothing is dropped for being old. The marks are today's: `*` Estimated, partial, shown and not counted.

**The top-up plan** names the fewest benchmarks to run, with this run's own times. On real saved runs:

| Run | Under v0.1 | To run again |
|---|---|---|
| LFM3 1.7B, quick, `candidate.16` | a whole Standard run, 63.1* | nothing |
| the same, as Complete | every benchmark has another last limit | all, at least 9.8 h and tau2 |
| Cascade 30B, standard, `candidate.11` | 62.2, tau2 was asked in another way | tau2 only, about 1 h |

The last one is what was in fact done by hand on 25 December. It took 77 minutes, on a slower card.

**Keeping the scale.** The index is the mean of its measured categories, each the mean of its counted benchmarks. A missing category
is left out and the number gets its `*`. So adding or retiring a benchmark moves everybody: Spark 4B scored 44.7 under `candidate.4` and
58 to 61 since `candidate.8`, with the same file.

**Recommendation: publish both numbers side by side for one version,** "v0.2 61 (v0.1: 63)", from the same run. The retirement rule
already keeps a retired benchmark for one version, so both can be worked out without asking anything twice.

*Rejected for now:* a formula from old to new. The log holds whole runs of eight models since `candidate.8`, seven on the quick tier and one
on standard. Only two of them, Spark 4B and LFM3 1.7B, also have a whole run from before the last real change of content, and both are small. Two
points are no mapping. Look again when about 20 models have run under both; until then differences between models are read benchmark by benchmark, which needs no mapping.

**Who drafts the next version.** A script, as a pull request, never by itself:

1. It reads the dated status snapshot (`feat/benchmark-status-data`: citations, room at the top, small models, time, each with its source).
2. It applies the admission and retirement rules in the definition and writes a next file with a changed role or a new entry.
3. The pull request holds that file, the output of `migrate`, each rule that fired with its evidence, and what the change costs: how
   many stored runs carry over and the hours to top up the rest.
4. Where evidence is missing it writes "not known" and proposes nothing. A person merges, or closes it.

The Hub's queue could later schedule top-ups from the same plan, oldest and most viewed models first.

## 6. The index by default

Today it is behind `INFERGRADE_EXPERIMENTAL_JOBS` and `INFERGRADE_EXPERIMENTAL_USER_IDS` on the Hub, and its worker starts from a command line.

1. **Decide** the table below, then publish v0.1: its file is frozen, and Runner's current index becomes v0.1.
2. **Runner:** the Mac's number at once chosen from memory (in progress); the definition added to the desktop app's file list; the
   speed check in the package.
3. **Hub reads v0.1:** one more pinned definition, tier names from the definition in place of the words `quick`, `standard`, `full`.
4. **Desktop app runs the index worker itself,** with one clear consent for the 1.2 GB of tools and the model download.
5. **Benchmark page** offers Standard, Complete, Extras and the speed check, for you alone behind the switch, then for everyone.
6. **The old suites** stay readable and stop being offered. Their results are not converted.

**What is left before a v0.1 run can be queued.** The worker offers every definition by name and SHA-256, a draft only with `--offer-draft`, and refuses a job
for another version before it fetches anything. Still to do:

- **The Hub reads the claim's `definitions`,** keeps it, and queues a job with `index_sha256` only where that very version is offered. Today it drops the field.
- **The Hub takes `index_sha256` in a job** and holds the report's `setup.definition` to it, as it does for the model's file.
- **A real machine runs one.** Only stand-ins have: no model was asked through this path.
- **The desktop app** carries no draft and cannot pass the option. It needs neither once v0.1 is the current index.

**What the rename touches.** Runner: the definition file, `FIRST` in `capability_index_batches.py`, the job's "batch goes with the quick
tier" in `capability_index_job.py`, the desktop's file list, the rehearsal workflow, tests and guides. Hub: `INDEXES`, `TIER_LIMITS`,
`BATCHES` and the batch rule in `capability_index.py`; `TIERS` and every `tier==='quick'` in `capability-index-queue-model.js`; the first
tier and the batch fields in `capability-index-queue.js`; one sentence in `capability-index-model.js`; fixtures, tests and two guides.

## 7. Yours to decide

| Decision | My recommendation |
|---|---|
| Is v0.1 `candidate.16` unchanged? | Yes |
| One last reply limit for both tiers? | Yes, 32,768, before v0.1 is published. It changes scores, so later is worse |
| MRCR out of Complete, into Extras? | Yes |
| Drop `full`? | Yes |
| Is "Standard" the word for a tier whose index is an estimate? | Yes, with the `*` shown. The alternative is about an hour more for tau2 |
| Speed check inside Standard and Complete? | Yes, first, and skippable |
| Is the check two cells, or also a short-prompt one? | Two. Add a third only if chat-length prompts turn out to tell something else |
| Which hosting question first? | Context and number at once: the tool exists. KV cache second |
| Two numbers side by side when versions change? | Yes, for one version |
| May a script open a pull request with the next version? | Yes, for a person to merge |

## See it

```bash
export PYTHONPATH=python/runner-core/src
python3 scripts/capability_index.py describe --index capability-index-v0.1
python3 scripts/capability_index.py plan --index capability-index-v0.1 --model spark-x2.6-4b --extras mrcr,scicode=20
python3 scripts/capability_index.py migrate --from candidate.16 --to v0.1
python3 scripts/capability_index.py migrate RUN_FOLDER --to v0.1 --tier complete
python3 scripts/speed_grid.py plan --model spark-x2.6-4b --check
```

No model was run for this proposal. The measurements are from the experiment log of 23 to 27 December 2026 and its saved runs.
