# Run the capability index (experimental candidate)

`scripts/capability_index.py` asks one model file the components of the capability index on this machine and
writes one report with an index number. It works from a plain checkout: no install, pairing, account or upload. (The experimental worker can also
run it as a job from a Hub and send the report there: `docs/experimental_worker.md`. A finished run can also be
[sent to the paired Hub](#send-a-finished-run-to-the-hub) afterwards.) An installed Runner has the
same command as `infergrade capability-index`; see [From an installed Runner](#from-an-installed-runner).

```bash
python3 scripts/capability_index.py plan --model spark-x2.6-4b --tier-name complete
python3 scripts/capability_index.py run --model spark-x2.6-4b --tier-name standard
python3 scripts/capability_index.py report --output index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard
python3 scripts/capability_index.py compare index-runs/model-a-v0.2-standard index-runs/model-b-v0.2-standard
python3 scripts/capability_index.py run --model spark-x2.6-4b --batch next
python3 scripts/capability_index.py pool index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard-batch-2
```

`plan` shows what would be asked and changes nothing. It names only the downloads that this machine still lacks, by what is in the harness cache and in the folder for models and servers (`--files`, as for `run`). `run` begins, or continues a run that was stopped.
`report` writes the report again from the saved runs. `run --batch next` asks the next part of each benchmark, and
`pool` reports the runs of one setup together ([batches](#batches)).

Questions, prompts, answer reading and grading are the pinned public harnesses' own: EvalScope 1.16.0 for IFBench,
[OpenAI MRCR](mrcr.md) and [LiveCodeBench](livecodebench.md), Inspect 0.3.298 with inspect-evals 0.30.0 for
[GPQA Diamond](public_harness_lane.md#gpqa-diamond), MMLU-Pro and [tau2 retail](tau2.md), and for BBEH mini,
[SciCode](public_harness_lane.md#scicode) and [BFCL](bfcl_single_turn.md) where they are asked, and Harbor 0.30.0 for
the [extension](#the-extension), Terminal-Bench 2.1 and 4.1, on request. The command starts the pinned llama-server,
hands each panel to the [public benchmark lane](public_harness_lane.md), has every finished panel graded again
offline, and adds up what the lane reports. It holds no prompt, parser or scorer.

## From an installed Runner

The run is part of Runner's Python package (`infergrade.capability_index`), and the script above only calls it.
An installed Runner has the same commands with the same options under `infergrade capability-index`:

```bash
infergrade capability-index plan --model /models/my-model-Q4_K_M.gguf --sampler temperature=0.6,top_p=0.95,top_k=20 \
  --sampler-source https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md
infergrade capability-index run --model spark-x2.6-4b --tier-name standard
infergrade capability-index report --output index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard
infergrade capability-index deliver --output index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard
infergrade capability-index compare index-runs/model-a-v0.2-standard index-runs/model-b-v0.2-standard
infergrade capability-index describe
```

Everything in this guide holds for them. `infergrade --all --help` lists the command among the experimental ones.

What the run reads beside its code is a set of files: the current index's definition, the panels it names, the lock
files of the benchmark tools, the sandbox and container files of LiveCodeBench and SciCode, Terminal-Bench's task
list, and the list of pinned servers. Which copy of Runner has them:

| Copy of Runner | Has the files |
|---|---|
| A checkout | Yes, all of the repository. |
| Installed on Linux with `scripts/install.sh` | Yes. That install is a copy of the repository's files at its release. |
| The desktop app | Yes, from the first release that is built after this change: the app's bundle list names each file, and a test keeps the list complete. No release with them has been built and tried yet. The app's window has no button for the run, and the app could not stop one in order if it had: it stops only its listener, the experimental worker and a few other commands that way, and this command is not among them yet. A job of the experimental worker is stopped in order. |

A copy that lacks one of the files a tier needs says "this copy of Runner does not carry the capability index run"
and runs nothing.

A report names the Runner that made it. From a checkout that is its commit, with `+changes` when files differ from
it. An installed Runner has no checkout to ask and its package records no commit, so it reports its version, such
as `v0.3.75`.

The other commands of this guide and of its neighbours are scripts of a checkout and are not installed as
commands: `capability_index_batch.py`, `server_session.py`, `setup_effects.py` and `speed_grid.py`.

**Trying an install before there is a release.** `scripts/install.sh` installs a published release. To install
what a checkout holds, build the Linux package there and hand its folder to `install_built_headless.sh`, which runs
the package's own `install.sh` on it. The package can only be built on Linux x86-64, with Rust for Runner's
native program and a C compiler for one of its parts:

```bash
cargo build --locked --release -p infergrade-runner-cli
python3 scripts/package_headless_runner.py --cli target/release/infergrade-runner --output output/headless
INFERGRADE_INSTALL_DIR=/somewhere/share INFERGRADE_BIN_DIR=/somewhere/bin bash scripts/install_built_headless.sh output/headless
cd /tmp && /somewhere/bin/infergrade capability-index run --model lfm3-1.7b --tier-name standard --output /somewhere/run --python /usr/bin/python3.12
```

The installed command reads nothing of the checkout: its launcher names the installed folder as Runner's root, and
the report says `v0.3.75` where a run from the checkout says its commit. Installing also sets up the listener's
default llama.cpp, as every install does; the index run fetches its own pinned server beside the run.

## On the two-GPU Linux server

Paste into Bash, best inside tmux. [Packet A](server_packet_a.md) has already shown that the cards, the driver and
the pinned server work there.

```bash
(
  set -e
  mkdir -p "$HOME/infergrade-4090" && cd "$HOME/infergrade-4090"
  if [ -d runner-index ]; then git -C runner-index pull --ff-only; else
    git clone --branch develop-claude https://github.com/bfogels/infergrade-runner.git runner-index; fi
  python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier-name standard
)
```

The first call fetches about 1.2 GB of benchmark tools, the questions of GPQA Diamond (2 MB), of MMLU-Pro and of
LiveCodeBench (124 MB), the pinned server (0.8 GB), the model, and the model that plays the customer in tau2 retail
(2.6 GB). The standard and full tiers also fetch 0.2 GB of MRCR conversations, and the full tier, where Docker runs,
1 GB of SciCode test data. Then it works through the components, the counted ones first and what is only shown after them, writes the report
anew after each, and prints it at the end. Results are in `~/infergrade-4090/index-runs/<model>-<tier>/`:
`index-report.txt` to read in the terminal, `index-report.html` as one page with charts that opens anywhere without a
network (see "The page" below), and `index-report.json` for programs. Questions, replies and logs stay in
`runs/<component>/private/`.

**Python.** The command itself runs under the system's `python3`, 3.9 or later. The benchmark tools are another
matter: they are installed once, into an environment of their own, and need Python 3.11 to 3.13 (3.12 or 3.13 for
Terminal-Bench). The command looks for one: the Python it runs under, then `python3.13`, `python3.12` and
`python3.11` on the PATH. Stock Ubuntu 22.04 has only 3.10. There, install a newer Python beside it, which need
not become the system's `python3`, and name it:

```bash
python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier-name standard --python /usr/bin/python3.12
```

Where `uv` is not installed, that Python also has to be able to make a virtual environment, which Debian and
Ubuntu keep in a package of its own (`python3.12-venv` for Python 3.12). The command checks all of this before it
makes a folder or fetches anything, and says in one sentence what it found and what will do. Once the tools are
installed, later calls need no `--python`. `capability_index_batch.py` takes `--python` too and hands it to every
run.

When the Mac desktop app supplies Python, each new benchmark environment keeps a private copy of that
runtime in the benchmark cache. This keeps Python cache files outside the signed app. Runner replaces the app's
signature on that copy's interpreter with an ad hoc one, because macOS does not let a Python with the app's
signature load packages that others built. The app itself is not changed. A Python installation you select
outside the app with `--python` stays in place.

Start with `--tier-name standard`. Its report gives the hours that Complete would take for this model
on this machine, from the time per question it just measured. That figure covers the components that ran, and
the report names what it lacks: the quick tier asks no MRCR and neither of the two benchmarks that only the full
tier shows, so their time is in no figure.

### Two models at once, one on each card

A model that fits one card leaves the other idle. Two runs can share the machine if each gets its own card and
says so. In two tmux windows:

```bash
python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier-name complete --cards 0 --share-machine
python3 runner-index/scripts/capability_index.py run --model minicpm5-15b-a2.5b --tier-name complete --cards 1 --share-machine
```

Each such run keeps its harnesses in its own folder, about 1.2 GB more, because one folder serves one run at a
time. For tau2 retail each run starts a customer of its own on the processor, and the memory check leaves room for
both. Two runs with conversations side by side have not been tried yet. LiveCodeBench's tests have time
limits, and two runs side by side share the processor: a right but slow program can fail there that would pass
alone, and the report counts the programs that the time limit stopped. Other scores are not affected. Times and tokens per second are no timing evidence, since the two runs share the
processor and the disk, and the report says so. Without `--share-machine` a run waits up to 30 minutes for the
machine to be free and then ends; the same command continues it later. Terminal-Bench never runs beside another run. A model that needs both
cards runs alone.

## The index is a definition file

`runtime/capability_index/<index name>.json` is the index: its four categories and the question each answers, the
benchmarks in each, whether a benchmark is counted or only shown and why, its reply limits, context and floor, the
panel each tier asks, and the batches of each benchmark. The run reads it and holds no list of its own. `describe`
prints it as a tree:

```bash
python3 scripts/capability_index.py describe
```

### The current index, v0.2

`capability-index-v0.2` is what `plan`, `run`, `describe` and the worker use when nothing else is named. It has two tiers, and four things
decide how it asks:

- **A model is asked at the highest reasoning effort that its maker documents.** See [Reasoning effort](#reasoning-effort).
- **Every single-reply question is asked once,** with one reply limit of 32,768 tokens, in both tiers. `candidate.16` asked again, with a larger limit, what ran
  out, except where a machine's free memory held enough questions at once. So whether two runs of one model were one setup hung on the memory of that day.
  Now the tier says how a question is asked, and no machine does. Benchmarks whose question is many replies keep the limit of one reply that they had:
  tau2 retail, BFCL multi-turn, AutomationBench and the agent tasks 8,192 tokens, SciCode 16,384 a step.
- **A machine decides only how many are asked at once.** Each place has 40,960 tokens of context from the start, for every benchmark that is asked several at
  once. A machine that holds two such places asks two at once, and one that holds one asks one at a time: still every question once, with the same limit.
- **`--one-queue` decides only when a question reaches the server.** Runs with and without it, and with other numbers at once, are one setup: `pool`,
  `compare` and `--batch next` take them together. It works for both tiers. tau2 retail is asked by itself after the queue. See [One queue](#one-queue).

| Tier, as shown and typed after `--tier-name` | Stored as | GPQA Diamond | MMLU-Pro | IFBench | LiveCodeBench v6 | tau2 retail |
|---|---|---|---|---|---|---|
| Standard | `quick` | 50 | 50 | 30 | 30 | not asked |
| Complete | `standard` | 100 | 100 | 90 | 90 | 36 conversations |

Standard is an estimate for broad comparisons, because it asks no tool use. For example, a model that scores 50% on each of its four benchmarks has a 95% interval of 41.5 to
58.5 with one batch, 43.8 to 56.2 with two and 44.9 to 55.1 with three. More batches usually narrow an interval and do not have to. A Standard run becomes a Complete index by asking what is missing: `migrate RUN --tier-name complete` names the
commands, and `pool` reports the runs together.

**A name is never used twice.** Once a definition is frozen its name never points to another file. Any change, however small, is a new name with a file of
its own: v0.2.1 after v0.2. `capability-index-v0.2.json.sha256` beside the file holds its digest, and a test fails if the file is another. A change of a harness lock
or a scoring version is such a change too, because the definition records both.

About the name: an earlier scoring system of the product counts as v0.1 in hindsight, the files named `v1.0-candidate.N` had working names, and 1.0 is kept for later.

`candidate.16` stays, unchanged: `--index capability-index-v1.0-candidate.16` asks it, a job that names it runs it, and saved runs of candidates are read with it. It
still asks again what ran out, or once where memory holds enough. The rest of this guide was written for it, and where it speaks of the quick, standard and full
tiers or of limits that escalate, it is about the candidates.

**Nothing carries over from a run of `candidate.16` or of a draft.** They asked with thinking on at the default of the chat template, and recorded no level. v0.2 records one, and a run
without a level is never pooled with a run that has one. `migrate RUN` says for each benchmark "reasoning: not recorded", and what else differs: most of those runs also asked again what ran out, and
a queue of theirs or a LiveCodeBench context of 34,816 tokens is another setup too. `compare` leaves such a pair of one model file out of the differences, and says why. Between two models it compares them and
notes that one level is not recorded.

#### Reasoning effort

`--thinking highest` is the default: the highest effort that the model's maker documents. `--thinking off` turns thinking off, and `--thinking low`, or another level that the model has, is for experiments.

| What is known of the model | Asked with | Recorded as `setup.reasoning.level` |
|---|---|---|
| Levels, such as low and high | the highest: the server is started with `--reasoning-effort high` | `high` |
| Thinking on and off, no levels | thinking on | `on` |
| It does not think | as it is | `does_not_think` |
| Nothing | thinking on at the default of its chat template. What the template shows is said beside it, and no level is chosen by it | `the_templates_default` |
| one whose template has an off, with `--thinking off` | thinking off | `off` |

- **What reaches the server.** llama-server gets the level as an option when Runner starts it. Before the first question it has to render a prompt that shows that the model's template took the level, or the
  benchmark is not asked. Every request says `enable_thinking` true or false, as before, and no request names a level: the harnesses are unchanged. With `--thinking off` it says false.
- **Off has to be off.** Some templates ignore the switch, and some turn off into one of their levels. So without thinking the server has to render another prompt than with it, and another one than at each documented level. Otherwise the
  benchmark is not asked, and the reason is said: `this model's template has no off: it asks at low`. Where no levels are declared, the usual names (low, medium, high, xhigh, max) are tried. Two different prompts for on and off prove nothing
  by themselves: the one for off can be that of a level. Each server's report has it in `thinking_off_proof`. A model's entry can say it in `reasoning.no_off`, with that level: then `plan` and `run` refuse `--thinking off` before
  anything is prepared. A job has no field for thinking, and is asked at the highest level.
- **Where nobody declared the levels,** thinking on is confirmed where it renders another prompt than off (`on_against_off`). `reasoning_confirmed.template` has what else the server's template was seen to do with the names low, medium, high, xhigh and max, and
  with one that no template has. If it refuses that one, a name with the default's very prompt is one that the default is rendered like (`rendered_like`), and the report says "the template's default, rendered like `high`". If that one renders the default too, or gets a prompt of its own, the
  label is withheld, and the report says only what was seen. The run asks at the default all the same: nothing here chooses a level.
- **What is said before the first question.** After `loading the model`, each benchmark has a line such as `asked with thinking off. Shown before the first question: the server's prompt is another one than with thinking on`, for off as for on and for a level.
- **Where the levels come from.** Each listed model has them in its entry with the link to its maker's page: LFM3 1.7B, MiniCPM5 15B and Ornith 1.5 35B have on and off, Spark X2.6 4B has low and high. For another file say
  `--thinking-levels low,high` (the lowest first), `on` or `none`, with `--thinking-source` and the link at a fixed revision. A model file in JSON has the same in `reasoning`. A line that says nothing is not refused: the model is asked
  at its template's default, and `plan`, `run` and the report say that its levels are not declared. A job of a Hub that links a model is such a case today, because a job has no field for it.
- **Sampler without thinking.** Where the maker names other settings for it, as for MiniCPM5 15B, `--thinking off` uses those. Then a run with thinking and one without it differ in two things, and `plan`, `run`, the report and `compare` name both.
- **Setups.** Runs at two levels are never pooled. `compare` sets two levels of one file side by side and says that the difference is also that of the levels, and in which sampler settings the two differ or that the sampler is the same. The default folder of a run that is not at the highest ends in `-thinking-off` or its level.
- **Not for the extension.** Agent tasks are asked at the template's default. With `--thinking off` or a named level they are refused.

**Replies that are cut off** are graded by the harness as they stand and counted for every benchmark. In the report's JSON each row's `reply_budget` has `ran_out_of_tokens` of `replies`, and for single-reply
questions `ran_out_while_thinking` (no text outside the thinking yet) and `ran_out_while_answering`. llama-server returns thinking and answer apart, so the two can be told. `index.ran_out` has the same for every counted benchmark in
one list. The text report has it under the table and the page beside each score. For tau2 retail it is the number of conversations with such a reply, and what the reply was doing is not known.

### The last candidate

`capability-index-v1.0-candidate.16` is the last candidate. Against `candidate.15` it asks and counts the same. Two
runs are now matched by every reply limit that a benchmark was asked with, in order, and not by the last one alone
([Matched by every limit](#matched-by-every-limit)). Since `candidate.15` tau2
retail is asked with the benchmark tool's own default, which sends every model its own earlier reasoning back
([Earlier reasoning](#earlier-reasoning)). Since `candidate.12` the standard and full tiers ask as many
questions at once as the cards hold, and sample on the card for a plain sampler, as the quick tier does. The reason is
the first standard run, a 4B model on one RTX 4090: 100 GPQA Diamond questions at the first limit took 51 minutes with
4 at once and the card 26% busy. Since `candidate.11` what a benchmark's sampling counts as is part of what makes two
runs one setup ([Sampling on the card](#sampling-on-the-card)). Since
`candidate.8` a quick run asks as many questions at once as the cards hold ([At once](#what-every-run-uses)),
LiveCodeBench included, and the quick tier no longer asks tau2 retail. What it counts:

| Category | Counted | Shown, never counted | On request |
|---|---|---|---|
| Reasoning and knowledge | GPQA Diamond and MMLU-Pro | BBEH mini, in the full tier | |
| Context and instructions | IFBench | OpenAI MRCR, in the standard and full tiers | |
| Coding | LiveCodeBench v6 | SciCode, in the full tier | |
| Tool use | tau2 retail, in the standard and full tiers | | AutomationBench, BFCL single-turn and BFCL multi-turn, shown |

Beside the index stands [the extension](#the-extension): Terminal-Bench 2.1 and 4.1, on request, each reported as
its own number and never part of the index.

Against `candidate.5`, each with what it rests on. The file's `changes` says the same.

- **Tiers are numbers of batches.** A batch is a stretch of a benchmark's fixed order, of the size of the quick
  tier's panel. `quick` is batch 1, `standard` the first two or three, `full` all of them. See [Batches](#batches).
- **MMLU-Pro is counted again,** beside GPQA Diamond. On 200 questions it put four models in the order of their size
  (35B 80.0%, 30B 73.5%, 4B 57.5%, 1.7B 54.0%) in under half an hour for a small model, and 16 of 112 recent releases
  cite it. The count of 5 of 31 that had it shown only in `candidate.5` was an undercount.
- **Terminal-Bench leaves the index and becomes the extension.** 23 of 112 releases cite Terminal-Bench 2.1, as
  many as cite AutomationBench and more than cite any other benchmark here, and a published item-response fit has
  it among the benchmarks that separate models best. But it adds little for models under about 8B, which pass almost
  none of its tasks, it needs Linux with Docker, and it takes most of a day. An index is one number on one scale
  that every model runs. So coding counts LiveCodeBench v6 alone, and Terminal-Bench is asked on request and
  reported beside the index. **This is a correction to `candidate.6` on the day it was written,** before any run
  named it: its first file counted Terminal-Bench 2.1 in the full tier, which made every quick and standard index
  an estimate, so that the asterisk said nothing. The file's `changes` says so, and a report names the file's sha256.
- **tau2 retail counts from 36 conversations on,** which is the standard tier. The quick tier asked 12 and
  showed them until `candidate.8` left them out. At 12 conversations it was a quarter of the quick index, a 1.7B model passed 10 of 12 where a 35B model
  passed 6, and a published fit gives it about a tenth of the information of the quick tier. So a quick index has
  no tool-use category, and says so.
- **OpenAI MRCR is shown and no longer counted,** by the definition's own retirement rule. None of the 112 releases
  cites it as an evaluation, two cards list "MRCR 200k" under synthetic training data, and in the one real run here
  a 4B model scored 20.7% against a floor of 0.19. What we run is OpenAI's MRCR (`openai/mrcr` at `f4c69fae`, its
  current head). "MRCR v2", which three recent cards cite, is not a newer version of it: it is another benchmark, by
  Google DeepMind, with one text prompt in place of chat messages and another scoring rule. Those three citations
  are at 128K tokens or longer, and its 8-needle bin of 16K to 32K has two conversations behind its rows. So
  **context and instructions counts IFBench alone, in every tier,** and nothing that needs a long context. A counted
  long-context benchmark is wanted and none qualifies today; LongBench v2's short bucket and MRCR v2 at longer
  lengths are the ones to assess.
- **Reply limits escalate** for the benchmarks of one reply and for LiveCodeBench. See [Reply limits](#reply-limits).
- **AutomationBench stays on request and shown.** It passed no task with a 4B model, its tools need a C++ compiler
  to install, and the pinned server fails on one large model's chat template with it. Its entry says what would
  bring it to a counted place (`path_to_counted`): the fix for a null field in a tool call's arguments in llama.cpp
  upstream, which is prepared and not yet posted; the pin moved from 1.0.5 to 1.0.6, the version that seven recent
  cards cite; a prebuilt, pinned wheel in place of the compiler; and runs on a small, a mid-sized and a large model
  scored on partial credit. Its harness takes a seed and a number of tasks, so it cannot be cut into batches.
- **IFBench's standard panel is 90 questions,** its batches 1 to 3, in place of the 100 that cut across batches.

**Why these.** The counted benchmarks are ones that current model cards cite. The definition holds a count
(`citation_count`), made by `scripts/benchmark_citations.py` on 24 December 2026: of 112 releases of open-weight text
models since 14 October 2026, 58 cite a benchmark the tool knows. 23 cite Terminal-Bench 2.1, 23 AutomationBench,
18 GPQA Diamond, 16 IFBench, 16 MMLU-Pro, 14 LiveCodeBench v6, 13 SciCode, 10 BFCL v4, 6 tau2-bench, 1 BBEH and none
OpenAI's MRCR. The block also counts by size of model. It is the tool's own block with one correction, which the
definition names (`corrected`): the tool counted one evaluation citation of MRCR that is a mention of training data.
Each benchmark's entry carries its own line of that count, and `describe` prints it.

Benchmarks age: models reach the top of them, or learn their questions, or model cards stop citing them. So a
benchmark can be replaced without touching the rest. A change is a new file with a new index name, never an edit,
and every report carries the name and the file's sha256. The file also states when a benchmark is taken in (cited
in current model cards, room at both ends, one machine without the network, graded by code by an unmodified public
harness, affordable, no prompt or scorer of our own) and when it is retired. A retired benchmark stays as a
diagnostic for one version, so the old and the new number can be set side by side.

**What the index does not do yet** is in the file too (`known_limits`). Categories have equal weight, and so have
the benchmarks inside one. The index holds no long agent task, which is what the extension is for. A published item-response fit suggests weighting each benchmark by how well it separates
models; we have no fit of our own, which would need 30 to 60 models run on every benchmark. That is planned and not
built.

What a definition can say without new code: which benchmarks a tier asks, also if that leaves a counted one out;
that a benchmark counts only from a number of questions on; that a benchmark is graded by running the model's
programs, which the run then only does in a sandbox; that a floor is read from the panel file; in words, what scores
a benchmark's floor and how published numbers of it were made; that a benchmark reports a second number beside the
one that counts; that a reply limit is the first of several; the batches of each benchmark; and which benchmark runs
only with an option of its own, on one panel or on a choice of several.

The files of `candidate.3` to `candidate.6` are still there, unchanged, for the reports that name them. A folder
that was begun under one of them is still reported and compared, by today's definition. It is in no pool: its record does not name the
definition, and `pool` takes only runs that were asked under one. For a quick run of
`candidate.5` that means: its 12 tau2 retail conversations are shown and not counted, it has no MMLU-Pro, and each
score that had one fixed reply limit says that this is another measurement than today's. A quick or standard run of
`candidate.6` asked with other reply limits than today's, so it is compared only with runs that had
the same ones. Start a run of another index in a new folder: a folder keeps the setup it began with.

Such a report is no run of today's definition, and says so: `asked_under` names the definition the run was asked under,
and one sentence stands in the text, on the page, in `compare` and in `pool`. A run records its definition since
`candidate.11`. For an older folder the report that lies there tells the latest one it can be, and without that the
report says that it is not recorded.

### The drafts of v0.1, and moving between versions

`capability-index-v0.1` is a draft beside the candidates. It counts what `candidate.16` counts, with the tiers `standard`
(there `quick`) and `complete` (there `standard`) and a list of extras. Nothing uses it unless it is named:

```bash
infergrade capability-index describe --index capability-index-v0.1
infergrade capability-index plan --index capability-index-v0.1 --model spark-x2.6-4b --tier standard --extras mrcr,scicode=20
```

`standard` is another tier in each of the two. A saved run is therefore read by what it asked, not by the word.

There is a second draft with the same content, `capability-index-v0.1-stable-ids`. It stores its tiers under the ids of the
candidates, `quick` and `standard`, and shows them as Standard and Complete. There are two ways to name a tier, and a line takes one:

- `--tier-name` takes the name that a person reads: `standard` or `complete`, in any case. Only an index that names its tiers has it.
- `--tier` takes the stored id, as ever. `quick` works. `standard` is refused, because it is the id of one tier and the name of
  the other: the refusal gives both ways to say it and what each asks. A name such as `complete` is no id and is refused too.


What happens to a script that says `--tier standard`, which is 416 questions in `candidate.16` and 160 in v0.2 and either draft:

| The script | What it gets |
|---|---|
| names no index | refused before anything runs, with the words that say either one |
| names `candidate.16` | 416, as ever |
| names `capability-index-v0.1` | 160: it asked for that index's own `standard` |
| names `capability-index-v0.1-stable-ids` | refused, with both ways to say it |
| continues a folder of the other index | refused. A folder is filled with one workload only |

`plan` and `run` begin with the index, the tier as shown and as stored, and the questions of each benchmark. `plan --json FILE` writes
the same as data. A program that wants the same tier again hands back `tier.arguments` from it, such as
`["--index", "capability-index-v0.1-stable-ids", "--tier-name", "complete"]`, and never has to choose between id and name. The
text plan prints them too, as "To select this tier again", with `--batch N` where a batch is asked. In the data the batch stands by itself (`batch`), and extras are in neither.

`migrate` reads and prints, and changes no run. It says what two versions differ in, benchmark by benchmark, and what
a finished run is worth under another one: which results are the same measurement, which are not and why, and the smallest
set of benchmarks to run so that nothing is missing, with a time from that run's own times.

```bash
infergrade capability-index migrate --from candidate.16 --to v0.2
infergrade capability-index migrate index-runs/my-run --to v0.2 --tier-name complete
```

The reasons, and what is not decided, are in [the proposal](capability_index_v0.1_proposal.md).

## Tiers

A tier is a number of batches. Every panel is fixed, and each is a stretch of one fixed order of its benchmark,
never chosen by what a model answered.

| Tier | GPQA Diamond | MMLU-Pro | IFBench | LiveCodeBench v6 | tau2 retail | Shown, never counted | Interval of one score at 50%, about | What it is for |
|---|---|---|---|---|---|---|---|---|
| `quick` | 50 | 50 | 30 | 30 | not asked | none | ±13 to 17 points | Batch 1. Does it run, how long does the model think, how fast is it. Not for comparing models |
| `standard` | 100 | 100 | 90 | 90 | 36 conversations | OpenAI MRCR 48 | ±10 to 15 points | A usable first number: the first two or three batches |
| `full` | 198 | 200 | 300 | 168 | 114 conversations | OpenAI MRCR 98, BBEH mini 115, SciCode 20 problems with 83 steps | ±6 to 9 points | Every batch, and what is shown beside the index |

**Only the quick tier's index is an estimate.** The index counts five benchmarks in four categories. The standard
and the full tier ask all five, so their index carries no asterisk unless this machine could not measure something.
The quick tier asks four: tau2 retail is not among them, so it has three categories and no tool use.
That is treated like any other counted benchmark that was not measured: the index carries `*`, and the report names
what is missing and why. There is one kind of index, not two.

**What is only shown costs time and never moves the index.** OpenAI MRCR is asked in the standard and full tiers,
BBEH mini and SciCode in the full tier, after the counted benchmarks. If one of them fails, cannot be prepared or
is left out, the index is the same number, is not marked as an estimate for it, and the run still ends as complete;
the report names what did not finish. The same holds for [the extension](#the-extension).

**What a run in hours gives up.** A tier is a sample of each benchmark, not the benchmark. The price of the sample
is the interval in the table, which is Wilson's for a score of 50% on that many questions. Every score is printed
with its interval and the number of questions it rests on, and a difference between two models that lies inside
the interval is not a finding.

**How long a tier takes.** Measured on one RTX 4090, whole quick runs: **81 minutes for a 4B model** that samples on
the card (GPQA Diamond 25, MMLU-Pro 17, IFBench 16, LiveCodeBench 21), and **43 to 45 for LFM3 1.7B** on the
processor. The definition holds these runs (`reply_limits.minutes`). From them `plan` prints a range for a quick run of a
file of 0.6 to 5.2 GB with 22,000 MiB free on the card: minutes for each GB of the file, divided and multiplied by 1.5. It gives
none for other runs. It also prints the most that each tier can write and what the earlier runs of the model wrote ([Reply limits](#reply-limits)). What is known:

- **The first real run of `candidate.6`** spent about three hours on the quick tier's 50 GPQA Diamond questions
  alone, with one 4B model on one RTX 4090, and was stopped there. That run is why `candidate.7` exists.
- **The first quick run of `candidate.7`,** the same model and card, 4 at once with one limit of 32,768: GPQA Diamond 34
  minutes, MMLU-Pro 19, IFBench 27. LiveCodeBench, asked one at a time, had 21 of 30 replies run out at 8,192 tokens and
  took about 4 minutes for each re-ask: about an hour and a half, and over three hours expected for all.
- **The first quick run of `candidate.8`,** the same model and card, 12 to 14 at once, sampling on the processor: GPQA
  Diamond 31 minutes, MMLU-Pro 17, IFBench 23, LiveCodeBench 32, about 105 in all, at 290 to 330 tokens a second.
- **MMLU-Pro:** its 200 questions took under half an hour for a small model, with a fixed limit of 8,192 tokens.
- **GPQA Diamond:** one 4B model at Q4_K_M on one RTX 4090 took 31, 53 and 90 seconds a question on the first 50,
  with fixed limits of 8,192, 16,384 and 32,768 tokens. With escalating limits the time depends on how long the
  model thinks: a question whose reply runs out is asked more than once. `plan` prints these figures.
- **A quick tier of `candidate.4`,** for a 4B model on an RTX 3090, took 110 minutes of benchmark time; IFBench's 30
  questions were 23 of them and tau2 retail's 12 conversations 18.
- **Not yet run to the end:** the standard and full tiers of any model.
- `plan` prints a guess in tokens for the first asking of each question. The figures for GPQA Diamond, IFBench and
  LiveCodeBench in it are guesses, and `plan` marks each; the definition says why. Not in it: replies that are asked again with
  a larger limit, the customer's replies in tau2 retail, and the time to test LiveCodeBench's programs (about 4, 12
  and 22 minutes for the three tiers, by a guess from stand-in answers).

**The panels.** GPQA Diamond's 198 questions are in one fixed hash order, cut into batches of 50, 50, 50 and 48.
MMLU-Pro's 200 are the first 200 of the hash order of `mmlu-pro-compare-1000-v1`, cut into four batches of 50 that
each hold every subject by its share. IFBench's 30 are batch 1, a draw of their own from the 300, and the other
270 follow by a hash in nine more batches. LiveCodeBench's 168 problems are in one hash order, in five batches of
30 and one of 18. tau2 retail's 114 tasks are in one hash order, in nine batches of 12 and one of 6. OpenAI MRCR is
the set with 8 needles in conversations of 16,385 to 32,768 tokens, 98 in all, in a fixed hash order, in batches of
24, 24, 24 and 26. Of what the full tier shows, `bbeh-mini-115-v1` is five questions in each
of BBEH mini's 23 tasks, chosen by a hash, and `scicode-20-v1` is the first 20 of the 59 problems of
`scicode-59-v1`, which are in a hash order too. `scripts/capability_index_panels.py` writes and checks them.

**Coding needs a sandbox.** LiveCodeBench is graded by running the programs that the model writes. The index asks
the lane to do that in a sandbox and nowhere else (`"model_code": "runs_in_a_sandbox"`), and never on the open
machine. Which sandbox is the [lane's choice](livecodebench.md#in-a-sandbox):

- macOS has its own, and needs nothing more.
- Linux has its own where the kernel allows it, as on Ubuntu 22.04 as shipped.
- Any other machine needs a container. Where Docker is running, the run's preparation builds it once (about
  1.5 GB, nothing is uploaded) and says so. It builds none where the machine's own sandbox works.
- **Without any of these, coding is not measured.** The command says so in the lane's own words, which name the
  container as the way on such a machine and no setting that would weaken it, leaves LiveCodeBench out, and the report's index is an estimate that repeats the reason. Asked for by name with
  `--components`, LiveCodeBench is refused in a sentence. `plan` makes the same check.

The report names the sandbox that tested the programs. Another sandbox is another Python and another clock, so
`compare` leaves the benchmark out for two runs whose programs were tested in different kinds, and names both. Each
run's own score stays in the table.

**SciCode needs Docker**, because the model's code is tested in a container without network. Only the full tier
asks it, and it is not counted. Where Docker is not running, the command says so and leaves SciCode out, which the
index does not need. Its first use fetches 1 GB of test data and builds the container.

`--components gpqa_diamond,ifbench` runs only some, and only ones that the tier asks: the quick tier refuses
`mrcr`. With `--extension`, `--terminal-bench`, `--automation-bench`, `--bfcl-single-turn` or
`--tool-use-diagnostic`, name `terminal_bench`, `terminal_bench_4`, `automation_bench`, `bfcl_single` or `bfcl` in
that list too: an option and the list have to agree, and the command says so if they do not.

## What every run uses

| | |
|---|---|
| Mode | `reference_v1`: thinking on, with the sampler that the model's card names. One seed (`--seed`, 1 by default) |
| Reply limit | Escalating, from 8,192 tokens: GPQA Diamond, MMLU-Pro, IFBench and LiveCodeBench up to 65,536, OpenAI MRCR and BBEH mini up to 32,768. Fixed: tau2 retail 8,192 for each reply of a conversation, SciCode 16,384 for each step, the extension's agent 8,192 for each reply. See below. `--reply-limit ifbench=32768` asks one benchmark with one fixed limit |
| Context | For the first limit: the reply limit plus 8,192 tokens for the question, rounded up to a multiple of 1,024, for each question in progress: 16,384 for GPQA Diamond, MMLU-Pro and IFBench. LiveCodeBench and MRCR: the reply limit plus 1.2 times the longest question or conversation. The lane adds the difference for each larger limit. tau2 retail: 49,152, where its panels need 32,768 for a whole conversation. SciCode: 49,152. The extension: 65,536 |
| At once | On NVIDIA cards as many as their free memory holds, and on Apple Silicon as many as [the Mac's free memory](#how-many-at-once-on-a-mac) holds, at most 16. Elsewhere 1. `--slots` sets the number, 1 to 16. The harness's own option, nothing else changes. It applies to GPQA Diamond, MMLU-Pro, IFBench, LiveCodeBench and BBEH mini. MRCR, tau2 retail, SciCode and the extension's tasks are asked one at a time |
| Programs | For LiveCodeBench only: the model's programs are tested in a sandbox, never on the open machine. See [Tiers](#tiers) |
| Customer | For tau2 retail only: `spark-x2.6-4b` at Q4_K_M, the same for every model under test, on the processor with 4 threads and a context of 16,384 tokens. See [Tool use](#tool-use) |
| Cards | `--cards 0` or `--cards 0,1`. Each listed model has its own default: the 35B model takes both cards |
| Time | `--hours`: at most 12 for one component, all its limits together. A run that reaches it has no score. The extension's tasks get the time their own limits allow, whatever `--hours` says |

**Several questions at once** shorten a run without changing a question, a limit or a score rule. They cost one
thing: a reply can no longer be reproduced from its seed, because the server batches differently each time. Two runs of one file with one seed and 8 at once had 96 of 160 replies in common.
`--slots 1` gives that back and takes proportionally longer.

**How a run chooses.** Each question in progress needs its own context on the cards, of the benchmark's own size. The run loads the model
once, reads from the server's log what a context and the model take, and from `nvidia-smi` what is free. It leaves 3%
and 512 MiB free. If the server then cannot load, it tries one fewer. Without those figures it asks the usual 4, or 2 for a file of 16 GB or more.
Each row records the number and why (`at_once_chosen`). How many were asked at once is no part of a setup, so runs
with other numbers are pooled and compared, and both commands name the numbers where they differ.

### How many at once on a Mac

The same look at the server's log says what a context and the model take. What is free is worked out differently,
because on a Mac the model shares one memory with everything else, and a server that takes too much does not end
while it loads: it pushes the Mac into swap. The model's Metal buffers may take the smaller of two figures:

- **What Metal recommends** (its working set), from the server's log: `MTL0 : Apple M1 Pro (12124 MiB, 12123 MiB free)`.
  The first figure counts. The second leaves out only what that server itself holds, not what other programs use.
- **What macOS can give without compressing or swapping anything**: the empty pages, the pages of files, which it can drop and read again, and the pages that
  programs have marked as not needed (purgeable and reusable), from `vm_stat` and `sysctl vm.page_reusable_count`. What programs hold themselves is not
  counted, even if it was idle for long. macOS does compress it when something large asks, but whoever it belongs to can want it back in the next moment.
  Taken off are the server's own buffers on the processor, and an eighth of the Mac's memory (`sysctl hw.memsize`) but at least 2 GiB. That part is for macOS, the
  programs in use, the benchmark tools and what the server keeps outside its large buffers, such as copies of its prompts' caches.

  This is what Linux calls `MemAvailable`: what a new program can have without swapping. The free pages alone are nearly always few on a Mac, by
  design. `kern.memorystatus_level`, the percentage of `memory_pressure`, is no such figure: it counts everything that is neither wired nor compressed already, also what
  programs are using. The pressure level says only that memory is short now, and a run does not start while it is raised.

**It looks for 45 seconds, before it loads the model for the first time and after.** The middle look counts, but never more than the lowest one and the part kept for
everything else together. One look can fall into a moment in which another program borrows gigabytes: macOS's own on-device model was seen to
wire 2 GB for 5 to 30 seconds about once a minute. That moment is what the kept part is for. Where the looks fall all the time, the lowest counts: so it is while
other programs take back what a server that just ended had pushed out. Where the last three are all below the middle one, it looks on for up to 45 more seconds, and if the
drop is not over by then it counts. Before each later benchmark or reply limit it looks again. Three looks as high as the figure in use, and not falling, are enough for that
figure to stand. As soon as one is lower all looks are taken, and what is lower counts.

A load can show memory that macOS gives back only when something large asks. It also pushes other programs out, and what they lost looks free until they want it back. So
the looks after the load count for more only where every one of them is above the figure from before and they do not fall, and of them the lowest counts.
If other programs have taken more meanwhile, the lower figure counts. Otherwise the figure from before stands. The report says the lowest, middle and
highest look and which looks decided (`decided_by`), and `at_once_chosen.memory` has every look (`looks_before`, `looks_after`).

**What a person can do about it.** Where closing other programs would bring more within reach, the run says so before it asks anything, and so does `plan`:
"Memory: 4 at once fit now. Other programs hold 14.0 GB. With them closed about 15 would fit". On a terminal the three largest programs are named beside it. Their names
are in no file, no report and nothing that is sent. Where a measurement of the number at once is kept for this model file, server and machine,
the first line of `plan` names that number and the day it was measured: "8 at once is the number that this server wrote fastest with on this machine (kept, measured 2026-12-28)".

From the smaller one, 3% and 512 MiB are left alone as on cards, and the model comes off. What remains is divided by one
question's context: at most the tier's 16, at least 1. A Mac with little free memory therefore asks one at a time, and
closing other programs before a run can raise the number, and closing them later does not. Larger reply limits are worked out again in the same way.
**Where not even one question fits** by these figures, a run that you start goes on one at a time, with a warning line and a note in its report. Its memory guard, which stops it when memory pressure
is critical, is then the protection. With `--unattended`, as the worker starts it, nothing is asked: "memory estimate exceeded available budget, run not attempted". It looks first before anything is
fetched, by what this model took when it was last loaded here, or else by the size of its file alone, and again when its server has said what it takes. Pages that are only mapped from the file are
counted in full. With `--unattended` the memory is read anew right before every start of a server, for the number at once that it is started with, also after the measurement of that number. Fewer than the run chose
by itself are taken only before it has asked with that number, and the report says from what to what. After that every later benchmark of the same context is asked with that number (`at_once_chosen.because` is
`as_this_run_began` where nothing else is known of it), or nothing more is started. Where such a look finds no room after some benchmarks are complete, the run stops there, says which are complete, keeps what was asked, and
the same command goes on. A number given with `--slots` then has to fit as it is and is never lowered. None of these endings says that the file cannot run on this machine.

If Metal or macOS does not give a figure, the run asks one at a time and says that the free memory could not be learned. With `--unattended` on a Mac nothing is started then: only the load that shows what
the model takes may begin without that figure, and also that needs a reading of the free memory.

That number is a ceiling. The setup says `at_once.chosen_by: this_macs_free_memory` with the tier's most, and each row's
`at_once_chosen` has the figures. In `measurement`, `tried` has every number that was measured, with its readings. `against` has only the larger candidates that were compared with the chosen number and lost:
a number that was measured because it is one fewer than a candidate (9 beside 10) is no candidate, and stands in `tried` alone. Where a measurement chose the number, `measured_by` is `this_run` or `an_earlier_measurement`, whose result was kept, and `measured_at` is when it was made. The text report and
the page say the same.

#### The fastest number below the ceiling

One more question at once can make a server slower. With llama.cpp b13368 a step takes much longer from 9 together than for 8, on
an M1 Pro and on an M5 Max, for some model files and not for others. Where such an edge lies depends on the engine, the quantization and the machine, so the run measures it, before
its first question. **This is a setup measurement of the server, not a result about the model.** No benchmark question is used and no reply is
read, graded or kept.

- **What is run.** The model's server with as many places as memory holds and the context of the run. For each number tried, a burst: that many
  requests in the first places, 128 tokens each with the end of the text ignored. Each place writes a text of its own: another of 16
  neutral prompts that are part of no benchmark, with another seed, and others again in each round. The places of a run write different texts too, and
  a model with experts uses other experts for each. Within a round all numbers get the same texts, and all of it follows from one fixed seed, so that a
  measurement can be repeated exactly.
- **With which sampler.** One of the measurement's own, the same for every model: temperature 0.8 and top_k 40, all else off. It is used for this choice only,
  and the run's sampler stays what the model's card says. **So the readings rank the numbers and are not the speed of the run.** With the model's sampler
  a run can be much slower: 374 against 668 tokens a second at 8 at once for one 4B model on an M5 Max.
  - Why it may differ: on the processor the places are sampled one after another while the model waits. That should add about the same time to each token at every number at
    once, and leave their order as it is. Observed on an M1 Pro with LFM3 1.7B at 1, 4, 8 and 12 at once: a sampler with top_p 0.95 and no top_k added 1.7, 1.7, 1.5 and 1.5 ms
    to each token, and that model's own 0.24, 0.26, 0.30 and 0.26. All chose 8. That is one machine and one model, and no proof: where two numbers lie
    close, the run's own sampler can make another one the fastest. It is not checked for a server that samples on the card.
  - Why it does: that 4B model's sampler has no top_k limit and costs another amount for each text, so its readings lay up to 18% apart from round to round, and
    real differences were lost in that. With top_k 40 they lay within 0.5%. It took roughly a third to a half of each step at 8 at once on these raw prompts. Benchmark replies may cost less,
    which is not measured.
- **Which numbers.** The powers of two up to the ceiling, and the ceiling. Engines change their code at a batch size, commonly a power of
  two, and between two edges more at once is faster. So only an edge or the ceiling can win. Where the ceiling loses to the edge below it, every
  number between them does too: it writes less than the ceiling, full or with one place idle. For the test below each of these but the
  smallest is also measured with one place fewer.
- **Which wins.** From the smallest on, a larger number has to pass two tests, by the medians of at least 3 rounds in alternating order. *When full* it
  writes more, by more than these readings differ from round to round: two standard errors of the difference between two numbers. *With one
  place idle* it still writes as much as the smaller one does when full. A run is not full all the time, and a number that is faster only while
  nothing is idle loses that again. Where the tests disagree the smaller number stands, and the report says which test decided:
  "12 at once was 2.1% faster with every place busy, but slower than 8 with one place idle, so 8".
- **When it ends.** When two rounds after each other give the same number, after 3 to 6 rounds and at most 300 seconds.
- **Paid once.** The result is kept in the harness cache (`at-once/`) for this machine and system version, model file, server build with its libraries,
  context and these settings. The run's sampler is not part of it, so one measurement serves every sampler of a model file. `--measure-again` measures afresh. Each other context, such as LiveCodeBench's or that of a larger reply limit, has a
  measurement of its own. Where more or less memory is free than last time, only the new ceiling is tried, beside the best number so far.
- **When it cannot be made** (the machine is busy, memory holds only one, the server does not start, the readings do not settle), the run goes on with what memory
  holds and says so.

The row then has `because: fastest_measured`, `chosen_by: measured_on_this_machine` and `measurement`: the ceiling, the numbers tried with
tokens a second for each and every reading, the `sampler` they were taken with, and `readings_are`, which says that they are not the run's speed. It is made on Macs only so far (`MEASURED_ON`).

`infergrade capability-index measure-at-once --model M --files DIR` makes the same measurement by hand. `--every-number` tries each number,
`--one-server-each` starts a server for each, and `--tokens`, `--rounds` and `--ceiling` set the rest. It looks at the memory as a run does, also where
`--ceiling` names a number. One that does not fit is refused before a server with that many places is started, with the number that does. With
`--one-server-each` only the numbers that do not fit are left out. A smaller `--context` makes room for more. The defaults above are provisional
until sweeps on more machines say how short a burst can be.

Measured on an M1 Pro with 16 GB, LFM3 1.7B Q4_K_M and b13368, with that model's own sampler, tokens a second at a context of 4,096: 94 at 1, 111 at 2, 208 at 4, 356 at 8, 292 at
9, 320 at 10, 366 at 12 and 443 at 16. From 9 to 16 every number was faster than the one before it, as from 2 to 8. The measurement took 22 to 69
seconds, and gave the same number each time. Bursts of 16 to 512 tokens, one server or a server for each number, and a context of 40,960
put the numbers in the same order.

`--slots N` asks exactly N at every limit, with no look at the memory and no measurement, and the report says so (`slots_given` in the setup). A Mac run that an earlier version began
one at a time continues with `--slots 1`.

### One queue

`--one-queue` (experimental, off by default) asks the benchmarks that take several questions at once at one shared server, so
that it stays busy until the last question of the run. See [one queue](capability_index_one_queue.md).

### Sampling on the card

`llama-server` usually picks each token on the processor. With many questions at once a fast card waits for that. A
run starts the server with `--backend-sampling`, so that the card does it, for a model whose sampler is plain.

**Plain** means: top-k off, no repeat, frequency, presence or DRY penalty, no mirostat and no XTC. Temperature, top-p
and min-p may be anything. Any other sampler runs on the processor, because of these quick indexes of LFM3 1.7B
(top-k 50, repeat penalty 1.1), three runs each way on RTX 4090s:

| LFM3 1.7B sampled | Quick index |
|---|---|
| On the processor | 59.2, 60.9, 57.4 |
| On the card | 65.6, 67.2, 64.4 |

Which setting causes it is not tested. Spark X2.6 4B, whose sampler is plain, differed by 1.4 points in one run each way.

| At once, 4B model, one RTX 4090, short replies | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| Tokens a second, on the processor | 191 | 381 | 472 | 532 |
| Tokens a second, on the card | 222 | 523 | 747 | 916 |

- **The sampler settings are the same,** and the lane checks them in the server's log as before.
- **What it counts as is part of a setup,** for `pool`, `compare` and `--batch next`. It goes by where each benchmark's
  replies were really sampled, not by what was asked for. Each row says it (`sampling.counts_as`), beside the place
  itself (`sampling.ran_on`):

  | Sampled | `counts_as` | Matches |
  |---|---|---|
  | On the processor, or on the card with a plain sampler | `as_the_processor` | each other |
  | On the card with a sampler that is not plain, which only `candidate.9` did | `card_sampler_not_plain` | only itself |
  | Partly on the card, unknown, or on the card with no record of the settings sent | null | nothing |

  - So two models are compared although one sampled on the card and the other, with a top-k, on the processor. One line
    names the two places.
  - Why a plain sampler may cross: one at a time with one seed, 9 of 10 replies of Spark X2.6 4B were the same both ways,
    and its quick index moved 1.4 points. LFM3 1.7B's moved about 7.
  - A run from before this was recorded sampled on the processor, unless it asked for the card.
- **A run never fails over it.** A server that does not start with the option is started without it. An attempt that breaks
  off with it is continued without it. A server that ignores it samples on the processor.
- **Each row says where it ran and why** (`sampling`), read from the server's log, and the report has one line.
- **Not asked for:** a sampler that is not plain (`the_models_sampler_has_top_k_or_a_penalty`), other
  machines than NVIDIA, the extension, and tau2 retail, BFCL and AutomationBench. Those last offer tools,
  whose calls `llama-server` reads with a grammar, and then it samples on the processor.

### Fewer at once

With `--slots`, when the server cannot load the model for the number
asked, the run tries that component again with half as many, down to one, and the report names the components
that were asked fewer at once. Their scores are untouched and their times are longer.

### Reply limits

**A fixed limit decides a thinking model's score.** One 4B model on the first 50 GPQA Diamond questions, with one
fixed limit each time:

| Reply limit | Score | Replies that ran out |
|---|---|---|
| 8,192 | 48.0% | 24 of 50 |
| 16,384 | 56.0% | 19 of 50 |
| 32,768 | 62.0% | 12 of 50 |

Every reply that had ended at a smaller limit was the same reply under the larger one. Another model, whose
published 4-bit score on that benchmark is 89%, scored 68% here at a fixed 16,384. Earlier runs said the same of
IFBench: at a fixed 8,192, one 4B model had 11 and 20 of 30 replies cut off while it was still thinking, and scored
40.0%, 50.0% and 26.7% in three runs. A score that mostly counts how often a model stops thinking in time is not
what a benchmark measures.

**So the limits escalate.** Every question of a benchmark of one reply, and of LiveCodeBench, is asked with 8,192
tokens. A reply that ran out is asked again with the next limit of the run's tier, up to the tier's last. The
replies that end cost nothing more, and only the others are asked again. The score is of each question's last
reply.

| Tier | Reply limits | |
|---|---|---|
| quick | 8,192, then 32,768 | Or once with 32,768 and nothing again, where the cards hold it. See below |
| standard | 8,192, then 32,768, then 65,536 | |
| full | 8,192, 16,384, 32,768, 65,536 | Every doubling, as every tier of `candidate.6` |

The lists are data: `reply_limits.by_tier` in the definition file. A tier without a list doubles. OpenAI MRCR and
BBEH mini stop at 32,768 in every tier: MRCR's conversation already takes up to 39,000
tokens of the context, and on BBEH mini small models write to the limit on most questions, where a reply that never
ends costs every limit on the way. Conversations (tau2 retail, AutomationBench, BFCL multi-turn), SciCode's steps
and the extension's replies keep one fixed limit: one item of theirs is many replies.

**What escalating costs, and what it buys.** A reply that ran out is asked again from its first token: the
unmodified harness can only ask again. So escalating saves no tokens: it writes more than asking once with the last
limit. A reply that never ends is written at every limit, 122,880 tokens for the four limits of the full tier and
40,960 for the two of the quick tier. What it buys is a small context for the first limit, so several questions at
once where memory is short, and a place for a tier to stop.

**Why the quick and standard tiers ask with fewer limits.** The first real run of `candidate.6`, one 4B model at
Q4_K_M on one RTX 4090, on the quick tier's 50 GPQA Diamond questions:

| Reply limit | At once | Asked | Ran out | Minutes |
|---|---|---|---|---|
| 8,192 | 4 | 50 | 22 | 12 |
| 16,384 | 1 | 22 | 18 | 31 |
| 32,768 | 1 | 18 | | on course for about 50 |
| 65,536 | 1 | | | on course for more than 60 |

About three hours for one benchmark of five. The limit of 16,384 ended 4 of 22 replies for 31 minutes, and every
re-ask ran at under half the speed of the first limit, because it was asked alone. Two things changed:

- **A re-ask is asked several at once too.** A larger limit needs a larger context for each question, so it asks as
  many as the cards hold beside the model, and never more than the first limit: worked out from what the first
  server logged about its own memory and what `nvidia-smi` says the run's cards have free, and one fewer each time
  the server cannot load. The line under the table says how many each limit asked at once
  (`escalation.rungs[].at_once`, and `at_once_chosen` with the figures behind it).
- **The quick tier stops at 32,768 and leaves 16,384 out; the standard tier leaves 16,384 out.**

**Once with the last limit, where the cards hold it** (`one_limit_where_it_fits`, the quick tier). A run that asks
several at once on NVIDIA cards first starts the server for that many questions with the tier's last limit each, where at
least the usual 4 (2 for a file of 16 GB or more) fit. A Mac does the same where its free memory decides the number, and
not with `--slots`. If
it loads, every question is asked once with that limit and nothing is asked again: the replies that end cost the
same, and nothing is written twice. If the server ends while it loads, the cards do not hold that, the run says so
and asks with 8,192 and then 32,768 instead. The row says which it was (`reply_limits_asked`: `[32768]` or
`[8192, 32768]`), and how many replies had not ended at the last limit. `--slots 1` never does this.

Worked out for the 50 questions above, from that run's counts and speeds, and not run:

| | Tokens written | Minutes |
|---|---|---|
| `candidate.6`: 8,192 four at once, then 16,384, 32,768, 65,536 alone | about 1,900,000 | about 157 |
| 8,192 and then 32,768, four at once | about 880,000 | about 36 |
| Once with 32,768, four at once | about 700,000 | about 29 |
| 8,192 four at once and then 32,768 alone, where the cards hold no more | about 880,000 | about 65 |

Behind it: 185 tokens a second alone and 406 with four at once, both from that run; 12 replies running out at
32,768, as with a fixed limit; 4,000 tokens for a reply that ended under 8,192 and the midpoint for one that ended
between two limits, which are assumptions.

#### Earlier reasoning

In a tau2 retail conversation the model is asked dozens of times. Whether it gets its own earlier reasoning back is
the harness's option `--reasoning-history`. Runner does not pass it, so the harness's own default holds: in the pinned
Inspect 0.3.298 that is `auto`, which for a local server comes to `all`.

| Run | `sent` | `resolves_to` | `because` |
|---|---|---|---|
| tau2 retail, since `candidate.15` | `harness_default` | `all` | null |
| tau2 retail, `candidate.14`, the template keeps it | `all` | absent | `the_template_keeps_earlier_thinking` |
| tau2 retail, `candidate.14`, otherwise | `none` | absent | `the_template_does_not` or `the_server_did_not_say` |
| Before `candidate.14` | `none` | absent | null |
| SciCode, since `candidate.14` | `none` | absent | `the_context_would_not_hold_it` |

- **A reader takes `resolves_to` where it stands, and `sent` otherwise.** The default and `all` are one setup.
- **Why the default.** Passing `none` was Runner's own choice, to keep requests short, and it caused a fault on one model.
  Nemotron-Labs Cascade 3 30B gave 60 of 635 replies of one or two tokens with `none`, and 0 of 526 with its reasoning
  sent back; its score went from 33.3% to 47.2%. A model that behaved with `none` is being run with the default to confirm.
- **The context holds it.** From that run's saved lengths, with 263 tokens for each reply that broke off: 35 of 36
  conversations need at most 33,841 of the 49,152 tokens for their longest request. The longest, of 114 replies, needs 43,670,
  so a reply of full length (8,192) would not fit after it. A conversation that outgrows the context counts as not passed.
- **SciCode never sends it back** (`the_context_would_not_hold_it`). In a saved run a third step would have needed 35,491 tokens
  before a reply of up to 16,384, which is more than 49,152, and SciCode has problems with more steps.
- **OpenAI MRCR cannot be helped.** Its earlier turns are the dataset's text and hold no reasoning.
- A tau2 retail run that was begun under an earlier definition cannot be continued by this version. Start a new folder.

#### Matched by every limit

`compare` and `pool` match two runs on a benchmark by **every** reply limit it was asked with, in order. One asked once with
32,768 tokens and one asked with 8,192 and then 32,768 are two measurements: they are not pooled, and `compare` gives
no difference between them on that benchmark. Both runs and all their scores are still shown.

- **Why.** Only the replies that ran out are drawn again. If half of a model's replies are short and right and half long
  and wrong, one draw scores 50%, and drawing the long half again scores 75%. That is an example and no estimate.
  `candidate.13` to `candidate.15` took the two as alike by judgement. Doing so again needs a measurement.
- **What a row says.** `reply_limits_asked` is the list, `[8192, 32768]`, and is what runs are matched by.
  `reply_limits_count_as` is its last limit, `32768`, and matches nothing by itself.
- **What still matches is compared.** A pair keeps its difference over the benchmarks that both asked with the same limits.
- **`--batch next` goes by the limits that a run plans.** Whether the cards hold the last limit at once is known only when the
  server loads, so on other cards a batch can turn out not to pool with the ones before it. `pool` then says so.
- **Another last limit is another measurement.** It leaves more or fewer replies without an answer. So a quick and a
  standard run are kept apart on GPQA Diamond, MMLU-Pro, IFBench and LiveCodeBench, and so is a run with a fixed limit
  below its tier's last.

**`plan` takes its time from a run like this one where there is one:** a finished run beside `--output` of the same model file, server build, machine, settings and number at once, over as many questions of each benchmark. It names that run, and
gives the time that its questions took and the tokens that it wrote. Runs in one queue and runs that asked one benchmark after another have a line each. In one queue no benchmark has a time of its own, so the table of what the runs wrote has
one row for the whole queue. The speeds with * then come from such runs alone.

**`plan --batch` says what the batch goes on from:** whether its questions are others than those of the batches before it, by the panels; which runs beside `--output` are finished batches of this setup; and which runs of the model are not, with what
differs, such as `off (thinking off, another sampler)`.

**`plan` prints the most a tier can write,** a ceiling and not the time to expect, for every tier and benchmark: every reply running to its limit, on
every limit of the tier, in tokens and in hours. The tokens are the ceiling. The hours are what they take at a speed: this model's own on this machine where an
earlier run beside this one measured it (`*`), and otherwise the one that the definition records, with the machine it was measured on. Yours may be slower or faster. Below it, what each earlier run of the model in that folder wrote: its
limits, tokens, minutes, tokens a second, and the replies that had not ended at the last limit. `--output` names
the folder that `run` would use; the runs beside it are read.

**Asked again, or continued.** These are two things, and a row says which its score is:

| | How | What a reply to a re-ask is | The row says |
|---|---|---|---|
| The default on NVIDIA cards, and on a Mac whose memory holds several | Several at once on every limit, a larger limit as many as the memory holds | Another draw for that question: an item gets up to one draw for each limit, and its first reply that ended counts | `re-asks are new draws` (`asked_again`) |
| `--slots 1`, and the default elsewhere | One at a time on every limit, with the same seed | The reply that ran out, with more room. The lane checks that each one begins with the one before it | `re-asks continued` (`continued`) |

`plan` says which of the two a run will be. For the exact continued run in the fewest tokens,
ask once with the last limit: `--reply-limit gpqa_diamond=65536 --slots 1` gives the same final replies, as one
fixed-limit measurement that says so.

- **The row says what each limit gave.** Under the table, a line for each such benchmark: the score had the run
  stopped after each limit, and how many replies ran out there (`escalation.rungs` in the JSON). A reply that still
  ran out at the last limit is graded as the harness grades it, and is counted under `ran out`.
- **The row says which kind its re-asks were,** in three words beside its state and on the line of its limits, with
  how many tokens were written twice. It is no caveat: both are the definition's measurement. Where a setup that
  should continue did not, for some reply, the lane's own caveat `re_asks_did_not_continue` says so and the run
  counts as asked again.
- **`--reply-limit COMPONENT=TOKENS` asks with one fixed limit.** Below the tier's last limit
  that is another measurement: the row says so, and `compare` leaves the benchmark out between it and a run that went further.
- **A run that stops between two limits,** at `--hours` or at its token budget, has no score yet and says what
  stopped it. The same command continues it, inside a limit or between two.
- **The offline regrade** grades every limit's replies again and compares the grades of each question's last reply.
- **`compare` and `pool` of this command read an escalated run** by each question's last reply, as any other run.
  The lane's own `public-benchmark compare` and `check-curve`, `index-components` and `setup_effects.py` refuse an
  escalated run for now.
- **A lane without escalating limits.** They are the lane's, from the version that has `public_harness_escalate`.
  A copy of Runner whose lane is older asks each question with the first limit alone: `plan` and `run` say so,
  the run's setup records it (`escalation.by_the_lane` is false), and each such score carries the caveat
  `reply_limit_not_escalated`. A folder is not continued across that difference.
- **[`reply_budget.py`](reply_budget.md) or an escalated run?** One escalated run already gives the score at every
  limit. The reply-budget script asks each limit as a run of its own with that one fixed limit, which is what a
  paired comparison of two limits on the same questions needs.
- **Not yet run:** a re-ask with several at once, and one asking with the last limit, with a real model. One real
  run asked with `candidate.6`'s limits, its re-asks alone.

Every report still prints, for its own run, how many replies passed and ended within 1,024, 2,048 … tokens, by each
question's last reply.

## The extension

**What can it do on long agent tasks in a terminal?** The index is one number on one scale that every model can
run. The extension is harder and is for models that clear the index: agent tasks in a terminal, where Harbor starts
each task in its own container, its Terminus 2 agent works there with the model, and the task's own tests decide.

```bash
python3 scripts/capability_index.py run --model ornith-1.5-35b-a3b --tier-name complete --extension terminal-bench-2.1:sample_12
python3 scripts/capability_index.py run --model ornith-1.5-35b-a3b --tier-name complete --extension terminal-bench-4.1:sample_6
```

| | [Terminal-Bench 2.1](agent_tasks.md) | [Terminal-Bench 4.1](agent_tasks.md#terminal-bench-41) |
|---|---|---|
| Tasks | `sample_12` or `sample_30` of 89; also `all` or one task's name | `sample_6` or `sample_12` of the 52 that run here; also `all` or one task's name |
| Time for the agent | each task's own, 15 minutes to hours | one hour a task, where upstream gives eight |
| Pointless under | about 8B: such models pass almost none of its tasks | about 25B: expect such models to pass none of its tasks. That is a judgement, and nothing was measured here |
| Needs | Linux on x86_64 with Docker, 30 GB of free disk | the same, with 8 CPUs and 8 to 16 GB for Docker, 60 GB of free disk, and a download of 460 MB of task files |
| Has run here | one task, on a Mac under emulation, in the lane | no: built and tested with stand-ins only |

- **It is asked only on request,** with `--extension BENCHMARK:TASKS`, which may be given once for each benchmark.
  `--terminal-bench TASKS` is the same as `--extension terminal-bench-2.1:TASKS`. No tier asks it, and a job of the
  worker does not.
- **Its numbers are its own.** Each benchmark is reported as the number of its tasks that passed, with an interval.
  It is never averaged into the index, in no category, and the two benchmarks are not averaged with each other.
  The report has it in a block of its own under the index (`EXTENSION`), the JSON under the key `extension`, and
  the page as a section of its own. The index, its interval, its asterisk and whether the run ends as complete are
  the same with and without it, also when one of its benchmarks ends without a result.
- **Look at the index's coding score first.** A model that solves few of LiveCodeBench's problems passes no task
  here. `plan` says for whom each benchmark is pointless. There is no automatic gate.
- **It needs Linux on x86_64 with Docker.** On any other machine, and without Docker, a request for it is refused
  in a sentence.
- **It takes hours to a day.** By the tasks' own limits, `sample_12` of 2.1 may take up to 11 hours and `sample_30`
  up to 31, `sample_6` of 4.1 up to 9 and `sample_12` up to 19. The run gives the tasks that time whatever `--hours`
  says, and `plan` prints the figure. One task at a time, and never beside another run.
- **Terminal-Bench 4.1's tests run outside the lane's network guard.** Harbor starts a container of their own for
  them, without the guard's file, and some tasks compile and run the agent's code there. Run it on a machine that
  holds nothing sensitive. The row says so.
- **A score here does not compare with published scores.** Published 4.1 scores come from all 66 tasks or the CPU
  set of 63, eight hours a task, three to five tries and another agent. Here it is 6, 12 or 52 tasks, one try, one
  hour a task, 100 turns of Terminus 2 and a quantised model. The row says that too.
- The score is the share of tasks whose tests passed, out of all scheduled tasks. A task that ended without
  its tests running counts as not passed, as in Harbor's own result, and the report says how many there were.
- A run that was stopped, or that has tasks left, has no result. The same command continues it.
- Tasks are graded once, in their containers. There is no offline regrade, and the row says so.
- Its tasks are not cut into batches and are not pooled.
- **`compare` sets two runs' extensions side by side task by task,** on the tasks that both asked, with the interval
  for paired pass or fail, and never in the index's difference. Runs whose agent had another reply limit or another
  most number of turns are not compared on that benchmark, and the line says so.
- **Neither benchmark has run on real hardware from this command.** Treat the first run as a test of the path, and
  for 4.1 run the lane's check with the tasks' own solutions first ([the lane's guide](agent_tasks.md#check-the-tasks-first)).

## Tool use

**Tool use is counted with tau2 retail** from 36 conversations on, which is the standard tier. The quick tier does
not ask it (see [the definition](#the-index-is-a-definition-file)). [tau2-bench retail](tau2.md) is whole customer
service conversations in a simulated online shop. The model under test is the agent: it has the shop's policy,
15 tools, and a customer who wants an order cancelled, changed, returned or exchanged. The harness writes both
sides' instructions, runs the shop and grades. One conversation is one question. It passes when the shop's
database ends as the task's own solution leaves it, and the agent said what it had to say.

The standard and full tiers ask the first 36 or all 114 tasks of one hash order: three or all ten of its batches. `--batch 1 --components tau2_retail` asks the first 12. Conversations are asked one at a time, each
reply of the model may have 8,192 tokens, the model's context is 49,152 tokens, and the lane ends a conversation
after 200 replies of both sides together. The panels need 32,768, which was the context until `candidate.4`; the
room above it is there because a conversation that outgrows the context counts as not passed.

**The customer is a second model.** tau2-bench needs one, and a score depends on it, so the index names one
customer for every model under test: `spark-x2.6-4b` at Q4_K_M (2.6 GB, Apache-2.0), with thinking off, answering
greedily, with a context of 16,384 tokens. It runs on the processor with 4 threads and takes about 5 GB of
ordinary memory, so that all graphics memory stays with the model under test and a model that only just fits can
still be measured. It writes a few sentences a turn, which a processor can do. The run fetches its file with the
model's, records it in the run's setup, and the report's Setup line names it. All of this is the definition's
`customer` block, with the reason.

**What a score says, and what it does not.**

- **It compares only between runs with the same customer.** `compare` leaves tau2 retail out of the differences
  of two runs whose customer file, context or threads differ, says so, and compares the rest. A folder is not
  continued with another customer.
- **It does not compare with published tau2 numbers.** Those use a strong API model as the customer, grade
  several tries of each task, and run the benchmark authors' own code.
- **The grader makes mistakes.** An independent audit (arXiv 2607.02577) found it disagreeing with experts on 11
  of 112 conversations: 8 wrongly failed, 3 wrongly passed. We have not repeated that audit.
- **Some tasks pass when nothing is done:** none of the quick tier's 12, 3 of the standard tier's 36, 7 of all
  114. Their share of a panel is its floor, read from the panel file, and the report says when a score is not
  clearly above it.
- **Only the end counts.** An agent that breaks the shop's policy on the way passes if the database comes out
  right, and a customer that gives a wrong detail or stops early makes a right agent fail.
- **The report says what it saw:** who played the customer; conversations that the limit of turns or messages
  ended, which are graded as they stood, and how many of those passed all the same; passes without any tool
  call; tool calls of the model that could not be read, which are the model's own failure: replies that the
  server could not read at all, each of which costs the model its turn, and calls whose arguments were no JSON,
  which are refused with a message to the model; replies of the customer cut off at its own 1,024 tokens;
  replies that the harness threw away with their turn; tries of requests that got no reply; conversations in
  which a reply of the model was cut off at its limit; and a longest request after which a reply of full
  length would not have fitted the context. Nothing is said per reply, so there is no reply-limit line.
- **Tokens and tokens per second are the model's alone.** The customer's are kept apart. The time is the whole
  conversation's, with the customer's replies and the tools.

**Where it is left out.** The customer needs memory beside the model: about 5 GB for itself and 4 GB for the
system, and on a Mac or a processor, where the model under test is in the same memory, 1.2 times the model's file
on top. A 16 GB Mac with a 9 GB model has too little; a machine with NVIDIA cards needs 9 GB of ordinary memory
whatever the model's size, and 14 GB when two runs share it. Where memory is too little the command says so,
leaves tau2 retail out, and the report shows tool use as not measured with that reason, as it does for coding
without a sandbox. Asked for by name with `--components`, it is refused in a sentence. `plan` makes the same check.

**What happens to a conversation without an ordinary ending** is [the lane's rule](tau2.md), and only the last two
leave the component without a score:

- **It grew longer than the model's or the customer's context:** it counts as not passed, whatever the harness made
  of it, and the run goes on. No number of them takes the score away.
- **It came to nothing that can be trusted:** the customer ended it before the model was asked anything, it ended in
  no known way, a reply has no known ending or length, or the harness gave it no single grade. It counts as not
  passed too, while there are few: at most one in twenty, one on a panel of fewer than twenty, and at the end no
  more than half the width of the score's 95% interval.
- **More than that,** and the component ends without a score. The harness holds those conversations as finished, so
  the lane cannot continue the run, and the command does not load both models again for it: remove
  `runs/tau2_retail` in the run's folder to ask it again from the start.
- **A server of either model failed on one reply every time it was asked:** that says nothing about the model. The
  run ends there without a score, and the same command continues it and asks that conversation again.

The row says beside its score how many conversations count that way and what the score would be had all of them
passed ([caveats](#the-report)). It also says when a run came near its context.

A run that was stopped, and one whose customer's server went away, continue with the same command as well, and
the conversation that was under way is asked again from its first message. For that the customer's
server has to come back on the port of the first start. If another program holds the port, the command says so
and starts nothing.

**What real models have shown so far:** one conversation with a small agent ran to its end and regraded to the
same grade. In one quick-tier run of `candidate.4` (a 4B model on an RTX 3090, with the context of 32,768 tokens
that it had then) the 12 conversations took 18 minutes. On those 12 a 1.7B model passed 10 and a 35B model 6, which
is why 12 are shown and not counted. **Not yet run:** the panels of 36 and 114, and how well this customer plays
its part across many tasks.

### AutomationBench, shown on request

```bash
python3 scripts/capability_index.py run --model spark-x2.6-4b --tier-name standard --automation-bench 12
```

`--automation-bench 12`, `30` or `102` adds [AutomationBench](automation_bench.md): business tasks in simulated
apps, which the model does by calling their APIs with three tools, within 50 replies. Code then checks the state
the apps are left in. The report shows it beside the index and does not count it. As many current model cards cite
it as cite Terminal-Bench 2.1, more than any other benchmark here. It is not counted because it does not run
everywhere and has not told models apart here: **it passed no task with a 4B model,** its tools need a C++
compiler to install, and the pinned server fails on one large model's chat template with it. Its tasks also cannot
be cut into batches: its harness takes a seed and a number of tasks for each domain, not which tasks.

- **Two numbers.** The row's score is the pass rate: a task passes only if every one of its checks holds, which
  is rare. The share of checks that hold (`partial_credit`) is reported beside it, in the row's remarks and as
  `also_reported` in the JSON. The index run counts one number for a benchmark, the one its definition names.
- One task at a time, each reply limited to 8,192 tokens, with a context of 65,536 where the panels need 32,768.
- **A task that outgrows the context** keeps the benchmark's own grade of the state it had reached, and the row says
  how many did. A task without a usable grade counts as not passed while there are few
  ([a few questions without a grade](#the-report)). With more of them the component ends without a score
  and is not asked again: remove `runs/automation_bench` for that. After a server that kept failing on one reply
  there is no score either, and the same command continues from that task.
- No second model, no Docker, and no code of the model's is run.
- **Its tools are an environment of their own,** about 0.8 GB, and need Python 3.13 and a C++ compiler. Where
  there is no such Python, the command says so before it fetches anything, as for the other tools: see
  [the lane's guide](automation_bench.md).
- A score from these public tasks is not a published AutomationBench score: those are made on held-out private
  tasks.

### BFCL single-turn, a diagnostic on request

`--bfcl-single-turn` adds [BFCL single-turn](bfcl_single_turn.md), 40 requests, and shows its score beside the
index. Until `candidate.2` it was counted, and until `candidate.4` every tier asked it. Its reply limit
escalates like the other benchmarks of one reply. It is not counted because
it does not tell models apart: on the benchmark's own leaderboard (April 2026) a 1.7B model has 83% of the classic
single requests and the best model 91%, and our panel of 40 gave a 1.7B model 82.5%.

It is one request with tools on offer and one reply. The harness
offers the tools through the server's own tool-calling interface and compares the model's calls with the
benchmark's answer key, with its copy of the authors' matcher. There are ten categories: one call, a choice
among several tools, several calls at once, their live-data versions, and two in which no tool fits. The panel
takes four items from each.

- **A model that never calls a tool scores 20%**, because in those two categories no call is the right reply.
  The report draws that floor and says when a score is not clearly above it.
- **A reply that was cut off before any call passes those requests too.** The report says how many did, however
  few, and what the score is without them.
- **A tool call that the server cannot read is asked for again,** up to nine times. With a sampled reply a later
  try can differ, so a model can get more than one chance. The report counts those requests. If no try works,
  the component ends without a score.
- **58 of the benchmark's 3,475 items are left out of the draw,** fixed before any model ran: 46 for which the
  harness marks the benchmark's own answer wrong, and 12 that send the same request as another item.
- **An answer that is right in another way than the key lists counts as wrong.** Nobody has measured how often
  that happens with this harness, so read small differences between models with care.

### BFCL multi-turn, a diagnostic on request

`--tool-use-diagnostic` adds [BFCL multi-turn](bfcl_multi_turn.md): 40 whole conversations in which the model
has to call tools. The report shows its score beside the index and never counts it. The reason is the benchmark's checker, which can fail a good conversation; the lane gives
this panel weight 0 everywhere, and this command follows the lane's own list, not only its own. It takes about
an hour on a fast card, because each of some 400 replies reads the whole conversation again.

## Models

These files are listed with their digest, the sampler from their maker's card and what the maker says of its levels of reasoning. `--model` takes the name. A run asks at the highest level. A listed file is known by its digest, also as a copy
with another name. What is said here of thinking off was read from the makers' published templates and from what Hugging Face shows of a GGUF in the repository, not from the file itself: the proof is the one that each run asks of the pinned server.

| Name | File | Size | Levels, or a switch |
|---|---|---|---|
| `lfm3-1.7b` | Q4_K_M | 1.1 GB | on and off |
| `spark-x2.6-4b` | Q4_K_M | 2.6 GB | low, high |
| `minicpm5-15b-a2.5b` | Q4_K_M | 9.1 GB | on and off |
| `ornith-1.5-35b-a3b` | Q4_K_M | 21.7 GB | on and off |
| `minico-m2.1-1.7b` | Q4_K_M | 1.1 GB | low, medium, high. No off: its template asks at low instead |
| `sage-a1.5-27b` | Q4_K_M | 17.4 GB | low, medium, xhigh |
| `llm-jp-4.2-8b-thinking` | Q4_K_M | 5.5 GB | medium, high. No off: its template asks at medium. Its card recommends no sampler, so these are the maker's evaluation settings |
| `cascade-3-30b-a3b`, `cascade-3-30b-a3b-q4_0` | Q4_K_M, Q4_0 | 24.7 GB, 18.3 GB | on and off |
| `muse-glimmer-1.5-30b` | Q4_K_M | 17.3 GB | low, medium, high, xhigh. No off: its template asks at xhigh |
| `nanbeige4.3-3b` | Q4_K_M | 2.8 GB | on and off |
| `qwen4-35b-a3b`, `qwen4-35b-a3b-q3_k_m` | Q4_K_M, Q3_K_M | 37.3 GB, 29.7 GB | low, high, xhigh |
| `flint-1.1`, `flint-1.1-ud-q3_k_xl` | Q4_K_M, UD-Q3_K_XL | 23.4 GB, 18.5 GB | neither, and no off. It thinks by itself. Until the pinned server has rendered its prompt from each file and Runner's entry has that, a report says that the level is not confirmed, and a run cannot count as a reference run |
| `ternary-bonsai-2.5-27b` | Q2_0 | 7.7 GB | medium, xhigh |
| `nemotron-3.5-bolt-e2b` | Q4_K_M | 4.1 GB | on and off |

Any other GGUF file on the machine takes its sampler on the command line, quoted from its model card:

```bash
python3 scripts/capability_index.py run --model /models/my-model-Q4_K_M.gguf --tier-name standard \
  --sampler temperature=0.6,top_p=0.95,top_k=20 \
  --sampler-source https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md
```

A file of 18 GB or more gets both cards unless `--cards` says otherwise, and `--label` gives it another name in reports. Or describe it once in a small JSON file
and pass that as `--model`:

```json
{"label": "my-model-q4_k_m",
 "path": "/models/my-model-Q4_K_M.gguf",
 "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95},
             "source": "https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md"},
 "cards": "0"}
```

Give `"url"`, `"sha256"` and `"bytes"` in place of `"path"` to have the file fetched and checked. At most `bytes` bytes are written, and
where other data has the file's name in the `--files` folder, it stays and the fetched file gets part of its SHA-256 into its name. The sampler has
to be quoted from the model card at a fixed revision: settings the card does not name are switched off, not left
to the server. The report keeps both: `setup.model.sampler` is what the card says, `setup.model.sampler_sent` every
setting that was sent. Where the makers say top-k is off, as for Spark X2.6, it stays off, although `llama-server` is
then slower with many questions at once when it samples on the processor.

## The report

The layout, with made-up numbers, for a standard run with the extension asked beside it:

```
InferGrade capability index, experimental candidate (capability-index-v1.0-candidate.6): measured on this model file, on this machine

Model     my-model-q4_k_m  (sha256 2222222222222222...)
Machine   NVIDIA GeForce RTX 4090
Setup     tier standard · thinking on, the makers' sampler · seed 1 · 4 at once · cards 0 · llama-cpp-b13368-linux-x86_64-cuda · customer spark-x2.6-4b-q4_k_m

INDEX     51.9   (95% interval 46.4 to 57.4)   416 questions · all counted components of this tier
          Never answered, graded wrong: IFBench 12 of 90 replies
          Mean of 4 of the index's 4 categories, each the mean of its components:
            Reasoning and knowledge     67.5   from GPQA Diamond, MMLU-Pro
            Context and instructions    50.0   from IFBench
            Coding                      40.0   from LiveCodeBench v6
            Tool use                    50.0   from tau2 retail

EXTENSION What can it do on long agent tasks in a terminal? Its own numbers, never part of the index and not averaged with each other.
          Terminal-Bench 2.1 3 of 12 tasks passed  (25.0%, 95% interval 8.9 to 53.2)   terminal-bench-2.1:sample_12 · 9.5 h

component          answered   score    95% interval questions ran out  panel                             med.tok     time    tok/s  state
GPQA Diamond            97%   60.0%    50.2 to 69.1       100      3%  gpqa-diamond-100-v1                  4100   38 min    180.2  ok, verified · re-asks are new draws
...
IFBench                 87%   50.0%    39.9 to 60.1        90     13%  ifbench-batches-1-3-v1               9800   55 min    210.0  ok, verified
OpenAI MRCR             92%   50.0%    42.7 to 57.3        48      8%  mrcr-8needle-32k-48-v1                900   40 min     20.1  diagnostic, not counted
tau2 retail               -   50.0%    34.5 to 65.5        36      0%  tau2-retail-36-v1                      28    1.5 h      0.2  ok, verified

answered: replies that ended on their own with text outside their thinking, or for programs with a program.
ran out: replies that the reply limit cut off, or for conversations those with such a reply.
No share that reached an answer for tau2 retail: a conversation is many replies and has no single answer.

Read before using a score:
  The index        Verified: an offline regrade gave the same grades for every counted score, and no answer holds thinking text.
  The index        Shown beside the index and never counted: OpenAI MRCR 50.0%
  The index        Compare only with an index of the same tier and components. Overlapping intervals decide nothing: `compare` pairs the answers.
  IFBench          12 of 90 replies cut off at 65,536 tokens, the last limit, so the limit may decide this score; 45 of the 78 that ended passed
  LiveCodeBench v6 The benchmark's own test runner executes a program inside the process that holds the expected outputs and records the result, so a program could in principle pass its problem without solving it. The grades have not been checked by an independent regrade: do not rest a decision on them alone
  LiveCodeBench v6 programs tested in Linux's own sandbox. Compare only with runs that used the same kind of sandbox
  tau2 retail      customer played by spark-x2.6-4b-q4_k_m on the processor. Compare only with runs that had the same customer, not with published numbersodel

What each reply limit gave: the score had the run stopped after that limit, and the replies that ran out there and were asked again with the next.
  GPQA Diamond       8,192: 48.0% (24 of 100 ran out)   16,384: 56.0% (11 of 24 ran out)   32,768: 59.0% (5 of 11 ran out)   65,536: 60.0% (3 of 5 ran out)   · re-asks are new draws, 420,000 of 1,230,000 tokens written twice
...
At the speed and reply lengths seen here, the components of this run would need about: quick 1.4 h, standard 4.1 h, full 9.0 h
Not in those figures, because this run did not ask them: full BBEH mini, SciCode
...
Not comparable with published numbers:
  GPQA Diamond is asked once for each question, where a published score can be the average of several askings;
  IFBench's authors run at temperature 0;
  ...
Experimental. The run uploads nothing: only a worker that took it as a Hub job, or `deliver`, sends the report there.
```

A quick run, which asks everything its tier has, counts four benchmarks in three categories:

```
INDEX     52.7*  (95% interval 44.4 to 61.2)   160 questions · all counted components of this tier
          * Estimated: Tool use was not measured
          Mean of 3 of the index's 4 categories, each the mean of its components:
            Coding                      40.0   from LiveCodeBench v6
            Tool use                       -   not measured (tau2 retail)
```

Further down, in full: `Not measured: Tool use (tau2 retail, asked and shown: it counts from 36 conversations on)`.

- **The first line says what was measured: this model file, on this machine.** Another file of the model, another
  quantization, another server build or another machine's setup is another measurement. `measured_on` holds it in
  the JSON, and the page says it under the model's name.
- **With the number stand its interval, the number of questions it rests on, and at most three caveats.** In this
  order of weight: the index is an estimate (with what is missing, by name), many replies came back empty (see
  below), replies never reached an answer (a
  counted benchmark with more than a tenth of its replies without one, with the counts), the scores are not
  verified (by name). A fourth one is not dropped: everything that is true of the index is said in full under
  "Read before using a score", in lines that begin with `The index`, with the reasons. The JSON has `says_first`,
  `says_below`, `read_before`, `never_answered` and `questions`. The page shows the same two lines under the number.
- **Many empty replies are a mark on the score, never a reason to drop it.** `Many empty replies (21 of 48): this
  score may measure a serving fault, not the model` stands on a row when more than a tenth of its replies have no
  text outside their thinking and no tool call, or at most 2 tokens. For conversations it is the share that holds
  such a reply. Replies that the reply limit or the context ended are left out of that share: they are said as cut
  off. A counted benchmark's mark also stands under the index, in `compare` and in `pool`; a diagnostic's stands on
  its row. Nothing is counted or verified differently. The counts are in each row's `empty_replies`, read from the
  lane's report of the benchmark: `empty_answer`, `output_tokens` and, for conversations, `reply_tokens`. A row with
  the mark has the caveat `many_empty_replies`, and the index lists such rows in `empty_replies`.
- **Every score carries its interval and its number of questions,** in the table, on the page and in a pooled
  report. One run's report sets no two models in an order. Where two models' intervals overlap, their indexes
  decide nothing between them, and the report says where a conclusion comes from: `compare`.
- **The index number** is the mean of the measured categories of the [draft index](index_components.md), each
  category the mean of its counted components. The draft has four categories of equal weight:
  reasoning and knowledge (GPQA Diamond and MMLU-Pro), context and instructions (IFBench), coding (LiveCodeBench
  where there is a sandbox) and tool use (tau2 retail from 36 conversations on, where there is memory for its
  customer; see [Tool use](#tool-use)). The number says nothing about long agent tasks: that is
  [the extension](#the-extension), whose numbers stand in a block of their own and never in the index.
- **A score is measured, and beyond that verified or not.** Measured means that the harness graded the replies
  and the run has a score. Verified is more, and two things together: an offline regrade of exactly those saved
  answers gave the same grades, and no answer holds thinking text. It is extra assurance. A score without it is
  not a worse score: it is shown, counted and compared like any other, and the report says in one line what it
  lacks. Nothing is hidden or left out for it.
  - **The index is verified when every score counted in it is.** Then a line under "Read before using a score"
    says "Verified: ...", and the page says "Index, verified". Otherwise the benchmarks that lack it are named with
    the number, and the line further down reads, for example, `Not
    verified: tau2 retail: the offline regrade failed: ...; IFBench: 3 of 300 replies hold thinking text inside the
    answer (1.0%)`. The number carries no mark for it. The asterisk is another thing: there the number stands for less than the index
    is meant to hold. An index can be estimated and verified, or neither.
  - **Why a score is not verified,** each in the row's `not_verified` with a word for programs and a sentence:
    the regrade failed (`regrade_failed`, with the lane's own words, for example that it ran out of time), the
    regrade has not run (`regrade_missing`), the regrade in the folder is of another run or of other answers
    (`regrade_of_another_run`), the benchmark has no offline regrade (`regrade_not_supported`), answers hold
    thinking text (`thinking_in_answers`, with the count and the share), the saved run does not record which model
    file it asked (`model_not_recorded`), the regrade gave other grades
    (`regrade_differs`), or it found that the report is not what its own saved files say (`regrade_contradicted`).
  - **Only the last two take a score out of the index,** because then the number itself is in doubt. The row says
    `NOT COUNTED`, and the score is still shown. For other grades it says on how many questions they differed, for
    the harness's own regrade and for the authors' scorer. Every other reason leaves the score counted.
  - **A regrade can end without grades, and the lane says which of two things that was.** Either the report
    contradicts its saved files, for example because a saved log changed since the run: the row's `regrade` is
    `contradicted`, with the lane's reason in `regrade_problem`, for every benchmark. Or the regrade could not be
    done here: `failed: ...`, and the score stays counted, not verified. The lane leaves the kind in the run's
    folder (`rescore-failed.json`), so `report` and `compare` know it too. The next `run` tries again. A
    contradiction stands until a regrade ends with grades.
  - **A regrade of programs is another matter.** For LiveCodeBench, and for SciCode's steps, a regrade runs the
    model's programs again under their time limits. A
    regrade of programs that differs does not take the score out: the run's own grade stays counted and is not
    verified. The next `run` in the folder grades once more, and only once: the first regrade is kept beside the
    second as `rescore-earlier.json`. If the second gives the run's own grades, the row's `regrade` is `matches`. If both differ, the row says on how many programs, which ones
    (`regrade_differs_on.items`), and how many of those the tests' time limit had stopped in the run, which is all
    that the saved reports hold of why.
  - **A regrade that once differed stays on record,** for every benchmark. If a later one matches, by `run` or by
    hand, the number stands and the score is still not verified (`regrade_once_differed`), and neither is an index
    that counts it. The row says on how many questions they differed (`earlier_regrade_differed_on`), and the index
    lists such benchmarks (`regrade_once_differed`). The report gives no cause, because nothing establishes one.
  - **A regrade belongs to a report, and `run`, `report` and `compare` check that in one way.** A regrade names
    the run's settings and the digest of the whole report, which holds every reply's digest and grade. A
    `rescore.json` that names other settings or another report says nothing about this score, whatever it says
    about its own: the row then reads "regrade of another run". A note from an earlier call that the regrade
    matched does not stand in for the file. `run` grades again in that case, and `report` and `compare`, which ask
    no harness, say that the score is not verified.
  - **A saved run of another model file or mode is no score of this run.** Each benchmark's own record names the file
    it asked (`model_sha256` in the row). Where that is not the setup's, the row has no score and says so.
  - **Which benchmarks have an offline regrade.** Every benchmark of `candidate.6` that runs through the public
    benchmark lane: GPQA Diamond, MMLU-Pro, IFBench (the harness and the authors' own scorer), OpenAI MRCR,
    LiveCodeBench v6 (the saved programs run again, in the sandbox and nowhere else), tau2 retail (the harness plays
    the saved conversations again, with a time limit that grows with their length), AutomationBench, SciCode (in its
    container), BBEH mini, and both BFCL diagnostics. The extension has none: its tasks are graded once in their
    containers. That does not touch whether the index is verified, which is about the index's own scores.
- **An asterisk marks an estimated index.** The index is meant to cover its four categories with its five counted
  benchmarks. Where one was not measured, whatever the reason (the tier does not ask it or asks too few questions
  of it to count it, the machine has no sandbox, no Docker or no memory for the customer, a model did not fit, a
  component was left out), the number is the mean of what was measured and carries `*`, the line below it names
  what is missing, and the reasons are further down. It stands in for the whole only if the model is about as good
  at what was not measured. So every index of the quick tier has an asterisk, for want of tool use, and a standard
  or full run with all five counted benchmarks has none.
- **Each row says how its replies used the reply limit:** `answered`, the share that reached an answer, and
  `ran out`, the share that the limit cut off. Nothing is measured for it: both are read from the rows that the
  score is read from, and no score changes. For a model that thinks before it answers the first is the more
  telling number, because a reply that is cut off in its thinking has no answer at all, and the harness grades it
  as wrong. A score of 62% with 68% answered says something else about a model than 62% with all answered. The
  report does not turn the two into a third number: the share right among the replies that answered is not a
  score, since the questions that a model answers in time are not a fair draw of all of them.
  - **It is the first figure of a row,** before the score, because it says what the score is a score of. With
    escalating limits it is about each question's last reply, and `ran out` counts the replies that ran out at the
    last limit they were asked with.
  - **What "reached an answer" means** is in each row's `reply_budget`, as `reached_an_answer_means`. For a
    benchmark of single replies (GPQA Diamond, MMLU-Pro, IFBench, OpenAI MRCR, BBEH mini, BFCL single-turn): the
    reply ended on its own, within the limit, and holds an answer outside its thinking, which is text or for a request
    with tools a call. It does not say that the harness could read the answer; replies that it could not read are
    counted under "Read before using a score". For LiveCodeBench: the harness found a program in the reply.
  - **Where it has no clear meaning there is no figure,** and `no_reached_an_answer_because` says why. A
    conversation of tau2 retail, AutomationBench or BFCL multi-turn is many replies and has no single answer; its
    `ran out` is the share of conversations in which a reply was cut off. For SciCode the lane does not record
    whether a step's reply holds a program. The extension has neither figure.
  - **In the JSON,** `reply_budget` holds the counts and the shares: `replies`, `reached_an_answer`,
    `ran_out_of_tokens`, each with its `_share`, and `ran_out_before_an_answer`, the replies that were cut off
    with no answer at all (still thinking, or for programs without one). The page shows both shares under each
    benchmark's name and both counts in its table.
- **Replies that never reached an answer are said with the index.** Where more than a tenth of a counted
  benchmark's replies hold no answer, because they were empty or cut off while the model was still thinking, the line `Never answered, graded wrong:` stands with the number in the text report. It then names every counted
  benchmark with such a reply, also those with fewer, with the counts (`never_answered` in the JSON, where `much` marks the ones above a tenth, `no_answer` in a row's `reply_budget`). A reply that was cut off in the middle of its answer is not among them: it is graded as it stands. Every row with more than a tenth of its replies cut off says so under
  "Read before using a score", with what the replies that ended scored. Where more than a quarter of a counted
  benchmark's replies were cut off, a line `REPLY LIMIT:` stands among the index's lines there, and `cut_off_much`
  holds it in the JSON: such a score may say how often the model stops in time and not what its benchmark measures,
  and it is part of the index. No number is changed by any of it.
- **The words after the interval say what the index holds of its tier,** and count only counted components: "all
  counted components of this tier", or "4 of the tier's 5 counted components. Not in this run: LiveCodeBench v6",
  and never the extension. Diagnostics have lines of their own: what is shown
  beside the index, a diagnostic that did not finish, a diagnostic of the tier that is not in the run. None of
  those changes the index or makes it an estimate.
- **A component without a score is named, never counted as zero.** The text report then says `PARTIAL: missing`
  and the components; the page names them under the index ("Without a counted score here").
- **Without any counted component there is no index,** and the report says why for each one: "none: no component
  is counted (MMLU-Pro: a diagnostic; IFBench: the offline regrade gave other grades)".
- **LiveCodeBench's score is the share of problems whose program passed every test,** with one program for each
  problem. A reply without a whole fenced block has no program and fails. The row says which sandbox tested the
  programs, and the remarks say how many replies held no program, how many programs the tests' time limit
  stopped, and how many left no result. Its time and tokens per second include the testing.
- **LiveCodeBench's grades are not protected against the programs themselves,** and every row with a score says so
  once, in the lane's own sentences ([why](livecodebench.md#what-a-program-can-reach)): the caveat
  `grades_not_protected`, whose count is all of the row's questions. It is a standing limit of the benchmark and no
  finding about a run, so the score is counted, and can be verified, as any other. `grade_integrity` holds the
  lane's whole statement. It is null for a run from before the lane made one; the caveat then says that its
  programs may have shared one sandbox, where a program could change other problems' grades. `compare` says it once for all models.
- **SciCode's score is the share of steps passed,** with the scientists' background text on, as in the lane. Whole
  problems are the sample, so its interval is wide. Compare two index numbers
  only when both come from the same tier and the same components.
- **The interval of a score** treats each question as one draw of the model. So it covers the choice of
  questions and the luck of this one run together, and one seed is enough for it to be valid. Earlier runs
  changed 5 of 28 grades between two seeds on the short MMLU-Pro panel; that spread is inside such an interval.
  More seeds or more questions narrow it. A pass-or-fail score has Wilson's interval, also at 0% and 100%: none
  of 46 right does not prove that the true share is zero. MRCR's mean of scores has the spread of its
  conversations with Student's t. SciCode has the lane's interval from resampling whole problems where at least
  ten problems have a passed step, and otherwise the spread of its problems with Student's t, which for 6
  problems reaches 2.57 standard errors where a large sample needs 1.96.
- **The interval of the index is put together from the intervals of the rows and from nothing else.** The
  distance from each score down to the low end of its interval is weighted, squared and added, and the root is
  the index's distance down; the same upwards. So an index of one component has exactly that component's
  interval, and an index of scores near 0% reaches further up than down.
- **The page** (`index-report.html`) is one file with no script: it opens from a folder, offline, on a phone, in
  light and dark. Under the model's name its first line says what was measured, where and when: "Measured on
  this model file, on this machine: NVIDIA GeForce RTX 4090 · 24 Dec 2026 · quick tier". Then one block: the
  index on the left, and on the right a bar for each category on one scale from 0 to 100%, with the benchmark
  under its name, its number of questions in words ("GPQA Diamond · 50 questions"), its 95% interval as a line
  across the end of the bar and its floor as a dashed tick. A category of several benchmarks has a line with its
  value and a bar for each benchmark; one that is shown and not counted says "diagnostic, not counted".
  - *The headline is a whole number:* "59*, likely 50 to 66 · 122 questions". Its interval is many points wide,
    so a decimal would promise more than it holds. The decimal is one hover away, on the number, and in the
    first row of "All figures". Every other figure on the page, the text report and the JSON keep one decimal.
  - *Where replies hit the reply limit, the row says so beside the score:* "21 of 30 hit the reply limit", in
    strong type where that is more than a tenth of the replies and quietly where it is fewer, and not at all
    where none did. With escalating limits it counts the replies that ran out even at the last limit.
  - *Little prose is open.* Open on the page are the title line, the numbers and the bars, and under the block
    at most two short lines: the asterisk's ("* Estimated: MMLU-Pro and Tool use were not measured.") and, where
    it holds, "Not verified: ...". How many replies never reached an answer is on each row ("21 of 30 hit the
    reply limit"), so the text report's line about it is not repeated. Nothing open explains what the reader is
    looking at where a label can.
  - *Closed until you open them:* "Shape by category", "Read before using a score", the reply-limit curves,
    "All figures" (every number with its decimal, the shares that reached an answer and that ran out, times and
    speeds), "Setup" (model file and its sha256, who made the quantization where that is known, machine, sampler
    and where it is from, seed, questions at once, the customer model, the question sets by name, server build,
    Runner version, index definition) and "How to read this".
  - *Notes are short list items, one fact each.* "Read before using a score" has a label for the index and one
    for each benchmark, and under it that benchmark's notes; a note that holds for several benchmarks is said
    once, under "Several benchmarks". A line of the index that only repeats a benchmark's own note (many
    replies cut off, thinking text in answers, shown and not counted) is left to the benchmark. The reason a
    definition gives for a diagnostic, or against published scores, is cut after its first part where it runs
    long and ends in "…"; the JSON and the text report have it whole. The standing sentence about LiveCodeBench's
    grades is one short sentence on the page.
  - *"How to read this"* is the one place for method: what the index is a mean of, what the line and the dashed
    tick on a bar are, what an interval covers, that scores are not comparable with published numbers, and that
    nothing is uploaded. No more than a handful of short items.
  - *"Shape by category"* is a spider chart for a reader who wants the shape: one spoke for each category, drawn
    only when three or more categories have a value, closed by default and under the bars. It shows no
    intervals and decides nothing. A comparison of two or three runs has the same section with one outline a
    run.
  - *Who made the file.* Where the run knows the Hugging Face repository that the model file was fetched from
    (a listed model, or a model JSON file with a `url`), the title line ends in "· quant by <owner>", and Setup
    has the repository and revision. It is `setup.model.source` in the JSON: `repository`, `revision` and
    `provider`. A local GGUF file has no source and the page says nothing: a file's name is no evidence of who
    made it. `--model-source https://huggingface.co/ORG/REPO/resolve/<40-digit commit>/FILE.gguf` states it, and the page then says "as stated, not checked". A link to a branch is refused, because it can point to another file tomorrow. The source is no part of what makes two runs the same setup, which the file's sha256 is.
  - *Units.* A row of tau2 retail counts conversations and says so; the extension counts tasks.
  - The look is `runtime/capability_index/report.css`, which the page writers of the index report, its
    comparison, the setup effects, the speed grid and the reply budget all inline. It holds the design system's
    colours, shapes and type stacks (Bricolage Grotesque and Inter Tight where they are installed or served,
    the system's typeface elsewhere: no font file is embedded and no font service is linked), and answers both
    the system's light or dark setting and a `data-theme` attribute. The Hub serves a copy of it; a test here
    holds the pages, the list of files an installed Runner carries and the desktop bundle to the file's sha256.
- **`state`** is `ok, verified` when the run finished, the offline regrade of its answers gave the same grades
  and no answer holds thinking text. It is `ok` when the regrade matched and answers hold thinking text, and
  `ok, regrade failed: ...`, `ok, not regraded`, `ok, regrade of another run` or `ok, graded once` otherwise:
  measured and counted, not verified. A regrade that gave other grades takes the component out of the index
  (`NOT COUNTED`), with its score still shown, except where the grading ran the model's programs, and so does one
  that found the report to contradict its saved files. A run that did not finish has no score, and `state` says why. A
  finished component is regraded once, not again on every continued call.
- **A few questions without a grade do not cost a score.** The harness may have saved no reply for a question, or
  given it no grade. While there are few ([the lane's rule](public_harness_lane.md#items-without-a-grade)) they
  count as not right and the score stands. In tau2 retail the conversations that outgrew a context or came to
  nothing count as not passed ([above](#tool-use)).
  - The row has `caveats`, a list of what the lane says beside the score, each with a name (`caveat`), a count
    (`items` of `of`) and a sentence (`words`): `items_without_a_grade`, `conversations_counted_as_not_passed`,
    `tasks_graded_where_the_context_ended`, `grades_not_protected`, `reply_limit_not_escalated` and, from the lane,
    `replies_not_ended_at_the_ceiling`. The sentences are also among the row's remarks.
  - A LiveCodeBench problem that its own sandbox could not grade falls under the same rule, and
    `without_a_grade.kinds` and the sentence name the reason
    ([where the line is](livecodebench.md#problems-without-a-grade)).
  - `score_if_all_right` is the upper bound: the score had every question counted that way been right.
  - **The bound is shown and not folded into the interval.** The score, its interval and the index are the
    harness's, with those questions as not right. The interval is about the choice of questions, and what is missing
    is no matter of chance. For tau2 conversations that outgrew a context the bound can lie above the interval.
  - Such a score can be verified: the regrade confirms the grades there are, and a question without one has none to
    compare.
  - `compare` pairs such a question as not right too, and says so under the table.
  - With too many of them there is no score. That is not 0%: the row's `no_score` and `state` say how many and why.
    Except where it says otherwise, the same command has the harness grade the saved replies again.
- **"Read before using a score"** lists what makes a score doubtful in this run:
  - thinking text left inside answers, with the count and the share: "3 of 300 replies hold thinking text inside
    the answer (1.0%)". The harness grades that text as part of the answer, so the score can be off by that many
    questions. The score stays shown and counted at any share, and is not verified. Where more than a tenth of a
    counted benchmark's answers hold such text, a line `THINKING TEXT:` stands among the index's lines under "Read
    before using a score", in the text report and on the page, and `thinking_much` holds it in the JSON, as
    `REPLY LIMIT:` does for replies cut off. Until `candidate_3` more than 1% took the component out of the index, which on the 30 questions of the
    quick tier was one reply;
  - more than 10% of replies cut off at the reply limit;
  - a score that is not clearly above its floor. Guessing scores 25% on GPQA Diamond, whose questions have four
    answers each, 8.4% on BBEH mini and 11.6% on MMLU-Pro's 200 questions, where each batch has its own figure
    (13.0% on batch 1). Repeating any one of MRCR's eight answers scores about 19%, and doing nothing at all passes
    3 of tau2 retail's 36 and 7 of its 114 conversations. What scores a floor is the definition's own word for each benchmark;
  - replies in which the harness could not read an answer. Inspect's reader for GPQA Diamond and MMLU-Pro wants
    a last line of the form `ANSWER: B` and counts anything else as wrong, also a right answer in bold or in a box;
  - for LiveCodeBench, the sandbox that tested the programs, replies without a program, and programs that the
    tests' time limit stopped;
  - SciCode steps that passed although their code can end the program before the tests run, and steps stopped
    by the 5-minute test clock;
  - no thinking in any reply although it was switched on.
- A score belongs to this model file, this sampler, these reply limits, this machine's setup and this one draw. It is not comparable with
  published numbers, and the report ends with the reason for each benchmark it asked, in the definition's words:
  GPQA Diamond is asked once where a published score can be the average of several askings, Inspect's MMLU-Pro
  uses no worked examples, IFBench's authors run at temperature 0, model cards do not say which LiveCodeBench problems they asked, and published tau2 numbers
  have a strong API model as the customer.
- **The hours for the other tiers** are for the components that this run asked, at the time per question it
  measured. The line below them names what each tier asks beyond that, which is in no figure.
- **The report's format has a name,** `version` in `index-report.json`: now
  `infergrade.capability_index_run.candidate_8`. Any change to what a number in the report means, or to the
  report's shape, gets a new name, so that a reader made for the old rule can say "newer format". A new index
  definition alone does not: the report names its definition and that file's sha256. `candidate_2` came with the
  index's interval being put together from the rows' intervals, Student's t for MRCR and SciCode, the new shape
  of a pair's difference, the customer in the setup and what a row of conversations carries. `candidate_3` came
  with `candidate.5`, because `estimated` and `not_measured` changed their meaning: an index is now also an
  estimate when its tier does not ask a counted benchmark, where a reader of `candidate_2` looks only for the
  tier's own. It also added `tier_leaves_out`, what scores a row's floor (`floor_is`), where a row's programs
  were tested and how they ended (`model_code`, `sandbox`, `programs`), a benchmark's second number
  (`also_reported`), `cut_off_much` and `projection_lacks`. `candidate_4` came with measured and verified:
  a row has `measured`, `verified` and `not_verified`, the index has `verified` (true, false, or null without a
  number) and `not_verified`, a pair of a comparison has `verified` and `not_verified`, and a comparison
  `all_verified`. A row's `regrade` now says `matches` or `differs` only for a regrade that names this report,
  can say `of another run`, and a regrade that differs has `regrade_differs_on`. And `counted` changed its
  meaning: thinking text inside answers takes no score out of the index any more, so an index of `candidate_4`
  can hold a score that an index of `candidate_3` left out, and `thinking_much` names the large shares.
  `candidate_5` came with a comparison that no longer refuses runs of other tiers, panels, limits, customers or
  sandboxes: a pair's `index_difference` can now be over fewer questions than either run asked
  (`shared_questions`), the file has `notes`, `components_left_out` and `tiers`, and its `tier` is null for runs
  of several tiers. A row of a report has `reply_budget`. `candidate_6` came with three changes to what a number
  means. A regrade of programs that differs takes no score out of the index; that began under the name
  `candidate_5`, so there `counted` can mean either. A tau2 score holds conversations counted as not passed, where
  one of them used to leave no score. And a score can stand with a few questions without a grade. A row with a score
  has `caveats`, and where they apply `score_if_all_right`, `without_a_grade`, `no_score` and
  `conversations.counted_as_not_passed`; `regrade` can be `contradicted`, with `regrade_problem`; and a pair of a
  comparison has `caveats` for each side. Added under the same name, before anything released read it: a
  LiveCodeBench row's `grade_integrity` and its caveat `grades_not_protected`. `candidate_7` came with
  `candidate.6`, and here the name changes although a new definition alone would not change it, because numbers mean
  something else. Whether a row is counted can depend on how many questions the run asked of it (`too_few_to_count`),
  so `tier_leaves_out` and `not_measured` can name a benchmark that the run did ask. A row's `reply_limit` is the
  first of several where the limit escalates, with `reply_ceiling` and `escalation` beside it, and `cut_off`,
  `reply_budget` and `passed_within` are then about each question's last reply. The index has `questions`,
  `says_first`, `says_below`, `read_before` and `never_answered`, the report `measured_on`, and the setup
  `reply_ceilings`, `escalation` and, for a batch asked again, `round`. Added under the same name with `candidate.7`,
  as new fields that change no earlier one: a row's `reply_limits_asked`, every limit it was asked with (one where
  nothing was asked again); `at_once` and `at_once_chosen` in each of a row's `escalation.rungs`; and the setup's
  `reply_ladders` and `escalation.one_limit_where_it_fits`. `reply_ceilings` is the last limit of the run's tier. A row can carry the caveat
  `reply_limit_not_escalated`. Added with `candidate.9`: a row's `sampling` and the setup's `sampling_on_card`; `candidate.10` added a reason to both.
  Added with `candidate.11`: `asked_under`, the definition that the run was asked under, beside `index`, the one it is
  read with, and the setup's `definition`; a row's `items_sha256` (the ids of its questions, sorted), `scoring_version`,
  `lane_sha256`, `model_sha256`, `sampling.counts_as` and `disputed`; `sandbox` on SciCode's row and `sampling` on agent tasks; and the index's
  `regrade_once_differed`. A comparison has `runs`, each with its folder, `asked_under` and `report_sha256`, the digest of
  the `index-report.json` in the folder, and each pair has `report_sha256` for both sides. And `batch` is part of this format: a run that asked a batch had a format name of
  its own in the prototype (`batches_prototype_1`) and has none now. Added after `candidate.13`: `empty_replies` on a row and on the index, the
  caveat `many_empty_replies`, and `many_empty_replies` for each run of a comparison and in a pooled report. Added with `candidate.14`:
  `reasoning_history` on the rows of tau2 retail and SciCode ([Earlier reasoning](#earlier-reasoning)), and with `candidate.15` its `resolves_to`. Since `candidate.16`
  a comparison's note `reply_limit` has both runs' lists of limits as its `values`, and there is no note `reply_limits_asked`. Added after it: a row's `machine` and,
  only where they apply, its `other_machines` and the setup's `machines`. Added to `candidate_7` on the day it was first
  written, before anything read it, so without a new name: `extension`, a part of the report of its own with the rows
  of what the definition's extension holds (each with `tasks`, `passed` and an interval), which are not among
  `components`; a row's `escalation.re_asks` with its words; and a comparison's `extension`. `candidate_8` came
  with what a public result has to show ([below](#what-shows-how-a-run-was-asked)) and with `time_per_task`, all as new fields. A pooled report is
  `infergrade.capability_index_pool.candidate_1`. `report`, `compare` and `pool` read the run folders again, so a
  folder reported under an older name is still read.
- **A report is experimental, and the run uploads nothing.** `index-report.json` says so at its top
  (`"experimental": true`: the index is new, and its method can still change), and the text report and the page end with that line. A report
  leaves the machine in two ways only: the experimental worker sends it when the run was a job from a Hub
  (`docs/experimental_worker.md`), and [`deliver`](#send-a-finished-run-to-the-hub) sends it when you say so. Both send
  `index-report.json` with this machine's folder names removed. Whether a delivered run is public is decided by the Hub and stated by the notice that both show, never by a field of the report. Reports before
  this format said `"publishable": false`, which was no promise that a run stays private. On its way to the Hub a report still gets that mark, because the Hub's queue refuses a report of any kind without it.

### What shows how a run was asked

Index results are made to be public, and a run counts as asked at the index's own settings only where its report shows that. So the setup of every report has these
fields, also where the values are the usual ones. Where a run's own files do not show a thing it is null or absent, and never filled in. By benchmark means an object
with the benchmarks' ids as its keys.

| In `setup` | What it is | Read from |
|---|---|---|
| `context_tokens` | By benchmark, the tokens of context that one place had, a whole number | the server's own answer (`/props`) at each start that asked questions |
| `kv_cache` | `{"k": "f16", "v": "f16"}`: the types of the KV cache. Null where one is not shown or the benchmarks differ | the server's log, from its start until the model was loaded |
| `kv_cache_by_benchmark` | By benchmark, the same pair or null | the same |
| `server_build` | `expected`: the build that Runner pinned when the folder was begun (`runtime`, `archive_sha256`, `server_sha256`, `beside_binary_sha256`). `ran`: what ran, by the same names, and `build` as the server names itself. `pinned`: true, false or null | the pin, the check of the archive, and the server's answer |
| `sampling` | By benchmark: `ran_on` (`card`, `processor`, `both` or null), `chains`, the sampler chain as the server logged it, and `settings`, the values that were in force. `settings` is null where two servers differ. `servers` has the same for each server that was asked, in order: `attempt`, `replies` (how many it wrote), `ran_on`, `chains` and `settings`, both lists. In a chain `?` marks a sampler that did nothing and `+` one that ran on the card. An agent task's server is not in it: that lane keeps no chain | the server's log of its replies |
| `reasoning_confirmed` | `confirmed` (true, false or null), `kind`, `against`, `because` and `prompts`, see below | prompts that the server rendered before the first question, and every plain question after the last |
| `harnesses` | By benchmark: `name`, `lock_sha256` and `packages`, a list of `name` and `version` | the lane's check of the installed tools |
| `overrides` | A list of `{"name", "value"}`: what was set otherwise than the index says. Empty where nothing was. An entry can have `follows`: what else changed with it, see below | what the run does, not the words of its command line |

These fields say how the run was asked, and every new run writes them, also where the value is the usual one:

| In `setup` | What it says |
|---|---|
| `one_queue` | true where the run was asked with `--one-queue`, otherwise false. Which benchmarks then shared a server is on their rows |
| `slots_given` | true where `--slots` or the job named the number at once, otherwise false |
| `at_once` | Whose memory decided the number at once, and the most. Null where memory did not decide |
| `asked_once` | true where the tier names one reply limit alone, otherwise false |
| `batch`, `round` | The batch and which asking of it this is, from 1. Without a batch `batch` is null and there is no `round` |
| `customer`, `terminal_bench_turns` | The second model of a conversation, and the turns set for agent tasks. Null where there is none |
| `reasoning` | The level and how it was asked. Null under an index that says nothing of levels |
| `model.source` | The `repository`, `revision` and `provider` of the file, and `known_from`: `fetched` where this Runner fetched this very file from there at a full commit, by a receipt that it writes when it has received and checked it (in `.infergrade-receipts` in the folder of the files, by the file's digest), and never for a file that was found there, `stated` where a person said it of a local file (`--model-source`, or a model file in JSON with both `path` and `url`), which nobody here checked. Without `known_from` the address is the setup's alone: the file was there already with no such receipt, and may have come from anywhere. Only a public locator is recorded: huggingface.co, a repository, a full commit and a GGUF file. For any other address the source is `{"locator": "not_public"}`, and the address stands nowhere, because it can be private or carry a key. `report` never adds it to an earlier folder. Null where nothing says a place. For public runs, InferGrade may ask Hugging Face about the repository and revision in your report and check the file's digest and size to show its name. |
| `model.size_bytes` | The size of the file that ran, measured. `report` adds it to an earlier folder where the file is still where the server loaded it from and has the run's digest, and leaves it out otherwise |
| `escalation.one_limit_where_it_fits` | true or false, where limits escalate |

A report without one of them is of a folder that an earlier version began: what it did not record is not known, and a missing field does not mean false or none. Runner leaves it out there too when it
continues such a folder, and matches it for `--batch next` and `pool` as before, except that a run whose record does not name the definition that it was asked under is in no pool. The format is still `candidate_8`, which no release had written when this was added.

A folder that an earlier version began has no `overrides`, and `expected` and `pinned` are null: what was set then is not known. On a row the same stands as `server` and `harness`.
The level itself, the levels that the maker documents and the page that says so are in `setup.reasoning` (`asked`, `level`, `levels`, `source`).

**Which proof there is of the level.** `reasoning_confirmed` names it in `kind`. Only prompts that the server rendered are evidence: text with something in it. A rendering that failed, was refused, came too late or is no such text says
nothing and differs from nothing, and neither does a level that nobody documents. A server that is busy is asked three times.

| `kind` | For a model with | What is shown | `confirmed` |
|---|---|---|---|
| `two_documented_levels` | two or more documented levels | The requested level renders another prompt than another documented level (`against`) | true |
| `on_against_off` | thinking on and off, no levels | On and off render two prompts from the same input | true |
| `declared_marker` | exactly one documented level | The model's entry declares words that its pinned template shows at that level alone, and they are in the prompt | true |
| `fixed_mode` | nothing to select | The model's entry declares the whole prompt of its one mode, and the server renders it, the same with thinking on and off | null: no level was selected |
| null | anything else | `because` says what is missing, such as `no_other_level_is_documented`, `its_levels_are_not_declared` or `no_fixed_mode_is_declared` | null, or false where something shows the contrary |

- **A kind stands only where all of it is shown.** Every start of a benchmark's server that was asked has to show it, and for the run every benchmark that was asked. One that does not takes the kind away,
  in whatever order they ran, and `because` names what is missing, a contradiction before a gap.
- **The benchmark's own requests have to be the selected ones.** For every kind a request with every field that the benchmark's tool sends has to render the selected prompt. Where a benchmark
  asks plain questions, each question with a saved answer is checked too, as the answers come and once more when the benchmark ends, however it ends: the server renders it again, and it has to be exactly
  as many tokens as the server counted when it was really asked. So `questions` is the row's `answered`, also of a benchmark that did not finish, and of a continued one with the answers from before.
  `prompts` has it: `questions`, `as_rendered`, and `told_apart`. That last one is a count of questions too: those whose prompt would have another number of tokens the other way, so that the check would have
  noticed if they had been asked that way. It is no count of faults, and 0 does not say that the level could not be shown: the report's line says which it is. For a switch at least one has to be told apart. Two levels can be two words of one
  length, and then `told_apart` is 0 and decides nothing. A conversation or a question with tools is shown by the request's form alone: its row has `prompts` null.
  A benchmark without a saved answer has no `server` at all: there is nothing to show.
- **No question is asked** where a model has two or more documented levels, or a declared marker, and the server does not show the level.
- **What an entry declares** stands in `reasoning` of a model's entry or JSON file, each with `template_sha256`, the digest of the file's chat template, and `source`, the pinned page that was read:
  `marker` with `text`, or `fixed` with `mode` (`thinks` or `does_not_think`) and `render_sha256`, the SHA-256 of the prompt of one user message `x`. It counts only with that very template and on the build that Runner pins.
  One example level in a card makes no fixed mode. The four listed models need neither: Spark X2.6 4B has two levels, and LFM3 1.7B, MiniCPM5 15B and Ornith 1.5 35B have the switch.

**Which server it was.** llama-server only loads its libraries, and it is the very same file in b13368 and b13714. So it takes two digests to name a build, and each row's `server` and `server_build` have
both: `server_sha256` of the program, and `beside_binary_sha256` of what lies beside it, by the name that each benchmark's own report has for it (the SHA-256 of the JSON list of `[file name, SHA-256]` of the
shared libraries, sorted by name). Every start of a benchmark's server is held to the same two. `ran.runtime` is the pinned build that has this pair, and not the name that the run was given. A pair of no pinned build
says `in no table of pinned builds`, or `given by --server-binary`. `archive_sha256` is of the release archive that Runner checked against its pin and unpacked, and null for a server given by hand. Its pair is
read when it is unpacked, and a folder that no longer holds it is refused.

**Which questions passed.** Each row with a score has `passed_by_question`, a string with one character for each question, in the order of `item_ids` in the row's panel file: `1` where it passed and `0` where it did not. A question
without a reply or without a grade is `0`, as in the score. It is as long as `questions`, and its ones are `passed`. In tau2 retail, AutomationBench and BFCL multi-turn one character is one whole conversation or task, which passed or did not.
It is null, with the reason in `passed_by_question_because`, where one character cannot say it: `scores_in_parts` (MRCR), `problems_of_several_steps` (SciCode) and `agent_tasks` (Terminal-Bench, whose tasks `compare` pairs by name and never
in the index). `not_the_questions_of_its_panel` is a fault: the saved report asked other questions than its panel holds. It tells InferGrade which questions of a public benchmark were answered right, by their place in it and without their text, reply or id. That is used to compare runs and is not shown: the notice before anything is sent says so.

- **A report of an earlier version.** `infergrade capability-index report --output FOLDER` writes a finished folder's report again, in this version's format and with these fields, from its saved replies and grades. It asks nothing, starts no server and
  leaves everything but the three `index-report` files as it was.
- **Pairing two reports.** Rows with the same `items_sha256` have the same questions in the same order. `compare` takes `index-report.json` files in place of run folders and gives the same differences and intervals from them.
- **The interval of one benchmark** is the score interval for paired pass or fail (Tango 1998), `score_interval` in `paired_difference.py`. It draws nothing at random. Of n questions, b passed only in the first report and c only in the second:
  the difference is (b - c) / n, and the interval holds every d for which |b - c - n d| <= z sqrt(n (2 q + d (1 - d))). There q is the likeliest share of questions that only the second passed if the true difference is d:
  (sqrt(B^2 - 8 n C) - B) / (4 n), with B = -b - c + (2 n - b + c) d and C = -c d (1 - d). z is 1.96 for one pair. With k pairs in one comparison it is the normal quantile at 1 - 0.05 / (2 k).
- **The interval of the index** adds the squares: each benchmark's distance from its difference to that end of its interval, times its weight, squared and summed, and the root of that, for each end by itself (`together`).

An override is what a person or a job set, and what can change an answer, a grade or what is asked. `plan`, and `run` before it fetches anything, have a line for each, such as `By hand: thinking off; the index's own is
its highest level. This run will count as other settings, not as a reference run.`

What follows from an override is no override of its own. Where the maker names other sampler settings for answering without thinking, `--thinking off` asks with those, and nobody gave them by hand. So the `thinking` entry has them in `follows`:
a list of `name` (`sampler`), `value` (`settings` and `source`, the page that names them) and `instead_of` (the same of the sampler with thinking). It is absent where the maker gives one sampler for both. The setup line, "By hand" and the lines of
`plan` and `run` print both samplers' values.

| Option of `run` | Field of a job | |
|---|---|---|
| `--reply-limit` | none | override `reply_limit`, where the number is not the index's own |
| `--thinking` | none | override `thinking`, for anything but the highest |
| `--thinking-levels`, `--thinking-source`, or `reasoning` in a model file | none | override `thinking_levels`, where Runner's own entry does not say the same |
| `--sampler`, `--sampler-source`, or `sampler` in a model file | `sampler`, `model.sampler`, a setup's own | override `sampler`, for a model file that Runner does not list, or with other settings. It is the maker's by its link, which nobody opened |
| `--components` | none | override `components`, with what of the tier was not asked. What this machine could not ask is in `left_out` |
| `--extras`, the option of one extra, `--terminal-bench`, `--extension` | none | override `extras` or `extension`: asked beside the index |
| `--hours` | `limits.component_wall_seconds` | override `hours`, for anything but 12. Too few leave a benchmark without a score |
| `--server-binary` | none | override `server_binary`, with its SHA-256 |
| `--terminal-bench-turns` | none | override `terminal_bench_turns` |
| `--python` | none | override `python`, its version. It changes no reply, and it is the Python that runs the grader and the model's programs |
| `--model` | `model`, `setup` | what is measured: `setup.model`, with the file's SHA-256 |
| `--index`, `--tier`, `--tier-name`, `--batch` | `index`, `index_sha256`, `tier`, `protocol`, `batch` | what the index itself defines: `definition`, `tier`, `batch` |
| `--slots`, `--one-queue`, `--measure-again`, `--cards`, `--share-machine` | `slots` | speed, or another draw: `slots`, `slots_given`, `one_queue`, `cards`, `shared_machine` |
| `--seed` | none | another draw: `seed` |
| `--label`, `--output`, `--files`, `--terminal-bench-free-disk`, `--unattended` | `job_version`, `type`, `model.label` | neither |

### Time per task

A row's `time_per_task` says how long one question took, from being sent until its whole reply was there, beside the others that were asked at once. The report has the
same over every question with one reply.

- **`median_seconds`, `p90_seconds` and `longest_seconds`.** Nine in ten took no longer than the second. It is the 90th percentile and not the 95th because a benchmark here
  has 30 to 100 questions: of 30 the slowest tenth is three, and a 95th percentile would rest on one or two. A time that is missing ranks as the longest, and `without_a_time` counts them.
- **`at_once`** is the number that it was measured under. With more at once each question takes longer while the run is shorter, so two times compare only at the same number.
- **`clock`.** `the_benchmark_tool`: the unmodified benchmark tool timed its own request. It sends no more at once than the server has places, so none waits at the server.
  `the_queues_door`: in one queue, from the moment that the question went on to the server. How long it waited before that is apart, in `waited`.
- **Only saved answers count.** The door notes a reply before the benchmark tool has it, so one that was never saved has a record too. A record belongs to an answer by the tokens of the question and of the
  reply. Replies that belong to none are in no figure, and `left_out` counts them. Where more replies than answers have the same lengths, nothing says which was saved: then the benchmark has no figure,
  the run has none, and `withheld` says why.
- **A conversation or a task counts whole.** tau2 retail and BFCL multi-turn: the conversation with the customer's replies and the tools. AutomationBench: the replies and the simulated tools.
  SciCode: a problem with its tests. Terminal-Bench: the agent's work on a task, without setting up and without the tests. `words` says which. They are not in the run's own figure.
- **None** where questions were asked again with a larger reply limit (up to `candidate.16`), and for a row or a run of several machines.

## Comparing models

```bash
python3 scripts/capability_index.py compare index-runs/model-a-standard index-runs/model-b-standard index-runs/model-c-standard --html models.html
```

Prints the models in the order of their index (in the order given where not all of them match, see below), each score with its interval, and for every pair the difference
on the same questions: for the index and for each component, with an interval and how many questions only one
of the two got right. A pair counts as different only when that interval excludes zero. Otherwise it says "no
clear difference", which is the usual answer on the quick tier. `--json` writes the differences for programs.

`--html` writes one page. It begins with what is established, for each pair: "No clear difference: +0.2 (−12.1
to +12.5)", the first run minus the second in index points. Then the runs as rows on one scale, **in the order
you named them** and not ranked, because bars sorted by score read as a ranking that overlapping intervals do
not carry. Each run has its own colour, in the index rows and in every benchmark's rows (up to three runs;
more are drawn in one colour). Under the index rows a small table says what each run cost: the output tokens
and the time, summed over its benchmarks as its report records them; a benchmark whose report holds no figure
is named and left out of the sum. Several runs of one model file are titled "2 runs of <model>".
Runs that share a model's name carry what tells them apart, on the page and in the printed text: the index that each was asked under
first, then its tier, batch, machine and folder, and no more of them than it takes: "lfm3-1.7b-q4_k_m (candidate.16)". Each run's row says "quant by <owner>" where its report knows the
file's repository, and one line says "Files are from different quant providers." where two known ones differ.
Closed until opened: "Shape by category" (two or three runs that each count three or more categories), "The
extension", "Read before comparing" (which runs are verified, what the runs differ in, and the caveats beside
the compared scores, one item each) and "How to read this".

- **`--json FILE`** writes the comparison for a program: `runs` with each one's index and scores, `notes`, and `pairs`
  with each difference and its interval. It is written on this machine and sent nowhere.
- **It reads the runs, not the reports.** Each folder's report is built again in memory from its saved runs, as
  `report` would build it with this version's index, and nothing is written into the folders. So two folders
  that were reported while the index counted something else are compared by today's index. A folder needs its
  `index-run.json`; one that this version cannot read is refused with the reason.
- **Several models: every pair's interval is widened for the number of pairs.** Among many pairs some look
  different by luck alone: with six equally good models, about one comparison in three showed at least one "is
  higher" at 95% each. So each of N pairs gets an interval at 1 − 0.05 / N (98.33% for three models, 99.17% for
  four), for all N to hold together at 95%. The text, the page and the JSON say how many pairs were tested and
  to what the intervals were widened. Two models alone are compared at 95%.
- **The intervals of the differences are the lane's own** for paired results
  ([paired differences](paired_difference.md)): for pass or fail the score interval, which keeps its width when
  few or no answers differ; for SciCode's problems and MRCR's conversations the resampling of whole groups, and
  where fewer than ten groups differ the spread of their differences with Student's t. The index's difference is
  put together from the components' intervals as the index is. No difference is more than 100 points, and no
  interval reaches further.
- **A pair that rests on fewer than 100 shared questions says so:** with so few, a handful of answers decides
  it. On 30 questions, four answers that only one model got right make "is higher" at 95%.
- **It compares what can be compared, and says what it could not.** Two runs can differ in more than their
  model. Each such difference is one sentence under the table and one entry of `notes` in the JSON (`component`,
  `what`, the two `runs`, their `values`, and `done`), and the rest is compared. Every run is checked against
  every other, whatever the order they are named in.
  - **Other reply limits, also on the way to the same last one, another customer model for tau2 retail, another most number of Terminal-Bench turns:**
    the component is another measurement. It is left out between those two runs (`done` is `left_out`, and
    `components_left_out` names it). Pairs that match on it are still compared on it.
  - **Another panel of the same benchmark:** the difference is taken over the questions that both runs asked
    (`compared_on_shared_questions`, with `shared_questions`). Panels that share no question leave the component
    out.
  - **Sampling that counts as another kind, another scoring version, another kind of sandbox for LiveCodeBench's programs:** left
    out in the same way (`what` is `sampling`, `scoring_version` or `sandbox`), as `pool` keeps them apart. For a run
    from before scoring versions the digest of the lane's code stands in.
  - **Another number of questions at once** leaves nothing out. It is always said (`at_once`, `done` is `noted`), with
    each run's number by benchmark in `values`. So is another place of sampling that counts as the same
    (`sampling_place`).
  - **tau2 retail with and without the model's own earlier reasoning** (`reasoning_history`): between two model files it
    leaves nothing out and is said (`noted`). For one model file it is another measurement (`left_out`).
  - **Two runs of one model file** are also held against each other in their sampler (`sampler`, with every setting that differs), and in context, KV cache types, server build and seed (`settings`). Both leave nothing out (`noted`).
    Where the reasoning differs too, its own entry has the sampler's settings in `sampler`: empty where they are the same, null where a run does not record them.
  - **Every run's index is always shown.** Where some benchmark does not match between all runs, the index column is
    each run's own index, in the order given, and a sentence says that it ranks none (`index_column` is
    `each_runs_own`). A pair without any benchmark that matches has no difference and is named
    (`pairs_not_compared`). The exit code is 0 whenever the table was printed, and 2 for a comparison that is refused.
  - **With three or more runs each cause is one line,** with the runs that each value holds for. `notes` in the JSON
    keeps an entry for each pair.
- **A quick and a standard run are compared on the questions that both asked,** where a benchmark's reply limits are the
  same in both. The tiers' panels are parts of one
  another for every benchmark: GPQA Diamond (50 of 100 of 198), MMLU-Pro (50 of 100 of 200), IFBench (30 of 90 of
  300), LiveCodeBench (30 of 90 of 168), tau2 retail (12 of 36 of 114) and OpenAI MRCR (48 of 98). tau2 retail is
  counted only in the standard run, so it is not among the differences of a quick and a standard run. A folder of
  `candidate.5` asked IFBench's 100, which share 16 questions with the 30 and 35 with the 90. Each pair says
  how many questions its differences rest on, for each component. **The table and the differences are then two
  things:** the index and the scores in the table are each run's own, over all the questions it asked, and a
  difference is over the shared questions only, so it is not the difference of two numbers in the table. One
  sentence says so before any difference, and the pair's line says "on the questions both asked". A quick run's
  index stays an estimate with its asterisk.
- **It still refuses** runs in another mode (thinking and sampler: no question was asked in the same way), a
  report that does not hold the questions of the panel it names, and a folder that this version cannot read.
- **Runs that are not verified are compared as any others.** Nothing is refused, no number is marked and no
  difference changes. One line under the table says which runs are not verified and why, for the scores that the
  comparison uses, or that every run is verified; the page has the same line. In the JSON every pair has
  `verified` (`first`, `second`, `both`) and `not_verified` with the reasons for each side, and the file has
  `all_verified`.
- **The extension is compared apart.** Where two runs asked the same benchmark of it, the tasks that both asked are
  compared task by task, under the comparison and in the JSON's `extension`. It is never among `components_used`
  and never in an index's difference.
- **An index with an asterisk keeps it here.** Two quick runs are compared on what the quick tier counts, each
  index is marked as an estimate, and one line says what that means.
- **The table is in the order of the indexes, and that order is no finding.** Only a pair whose difference has an
  interval that excludes zero is called different; every other pair reads "no clear difference", also when the two
  indexes in the table are points apart. The page says under its bars that two overlapping intervals decide nothing.
- **Runs that count different components** are compared on what all of them count: each index is taken again
  over those components and the table says so. A score that is shown and not counted in a model's index carries
  a dagger, and a component that a model did not run or has no score for is shown as missing. Both are left out
  of all differences.
  Where the pairs do not all have the same benchmarks to compare, each index stays the run's own.
- **Runs that share no counted component** are shown with their own indexes and scores and without a difference, and one
  sentence says why.

Each question's difference is one draw of both models, so its interval holds the choice of questions and the
run-to-run luck of both.

## Stopping and continuing

Ctrl-C once stops in order within seconds, and so does `kill` (SIGTERM), also while the command fetches, prepares
or waits. The same command continues: finished replies are kept. A component whose server or harness broke down
is continued from its saved replies twice more within the same call. If another benchmark or model server is
running, the command waits up to 30 minutes for it to end, and then ends itself. The same holds where another
run of the public benchmark lane has the machine without a model server to show for it, as the normal listener
does while it downloads or uploads: the command waits for the lane's lock, and ends as on a busy machine, with 2
and the sentence that it stayed busy, never with a fault.

**A run that goes on keeps its number at once, and looks at the memory first.** On a Mac where memory chose the number, the command works out by the
[same rule](#how-many-at-once-on-a-mac) whether that many still fit. If not, it waits up to 30 minutes for memory, and then ends without
starting a server and without changing anything. It says what the run needs and what can be used now: close other programs and give the same command again, or begin
a new folder, whose number is chosen anew. With `--slots` nothing is looked at, as at the start.

**A program that may still run ends the call.** On macOS a program that a model wrote can leave a process
running. Runner ends it, and the run goes on. If Runner cannot be sure that it ended, in a run or in a regrade,
nothing else is started: the command names the PIDs and ends with 3, LiveCodeBench has no score, and the report
keeps every score from before. Check and end those processes, then give the same command again. It has the saved
replies tested or regraded again and goes on. Nothing is tried again by itself. A batch starts no other model
either. See [what a program leaves running](livecodebench.md#what-a-program-leaves-running-on-macos).

After a stop in a regrade, the score is withheld in the report of the stopped call. The benchmark itself had
finished, so the next `run` counts its score again: verified if the regrade ran and matched, and not verified if
the regrade could not run, for example because LiveCodeBench could not be prepared. Not verified is a mark: the
score counts, and the command can end with 0.

**What an abrupt end leaves.** A benchmark's folder is removed and begun again only when its records show that nothing
was asked: the model could not be loaded. The records of all its reply limits are read for that. Where the files do not
say, the folder stays as it is, that benchmark has no score in this call, and one sentence says which file is the
reason. The other benchmarks are asked. To ask that one from the start, move its folder under `runs/` away.

**A folder continued on another machine, or on this one after something changed.** What an earlier call
finished keeps its score, also where this machine could not ask it today: no sandbox, no Docker, no memory for
the customer. The command says that it is finished and not asked again, and it is not listed as left out. What
an earlier call only began, and this machine cannot ask, is left out with the reason and has no row in the
report; its saved replies stay in the folder for a call that can ask it.

The command says in one line that the folder was begun on another machine, and goes on: scores do not depend on
it. Each row's `machine` (its cards, processor and system) is read from that benchmark's own server log, and is
null where no log names one. Where the rows' machines differ, the header gives their number, each row names its
own, the report's setup lists them as `machines`, and there is no estimate of hours for other tiers. Speeds of
two machines are never averaged: a benchmark that was itself asked on two has `other_machines` and no tokens
per second.

**A download that brings nothing ends.** A pass that leaves no more of a file than there was counts as a failed
try, whatever the server answered, with a longer pause before each next one, and after eight the command ends
and says how many bytes came. A link to a page about a model, in place of the file, ends this way.

**Tools that only a shown benchmark needs.** If the tools of a benchmark that is only shown, or that runs on
request, cannot be installed, that benchmark is left without a score and says why, and the others run, as when
its own preparation fails. Asked for alone and by name, it ends the run with the reason. Tools that a counted
benchmark of the tier needs still end the run.

To change the setup (model file, label, sampler, seed, slots, cards, tier, server, reply limits, `--hours` or the
most turns of a Terminal-Bench task), choose another `--output`: one folder holds one setup, and the command
refuses to mix two. It also refuses a folder whose tier now names another panel for a component or whose
customer model is another one, and a saved run that asked another panel than the run does is shown as a problem
of that component, with no score. A tau2 retail run with too many conversations that came to nothing [cannot be continued](#tool-use).

The command ends with 0 when the index is complete, with 2 when it is not or when the command refuses, and with 3
when it was stopped, or stopped itself because a program may still run. Complete means that every counted benchmark this run asked has a counted score. An estimate
can be complete: a quick run, and a run that left a benchmark out because the machine cannot ask it, end with 0.
A diagnostic beside a complete index does not change that: if it did not finish, the last line says "complete; a
diagnostic did not finish" and names it. Whether the index is verified changes no exit code. The report's text
and page are put in place whole, as its JSON is, so a run that is stopped while it writes leaves the earlier
ones. Without `git` on the PATH the report names its Runner version as unknown. A folder continued by a later version of the command names, for each
component, the version that asked it, in the text report and on the page.

A benchmark that broke off (`harness_failed`, `server_exited`) because the model's server ran out of graphics memory says so in words, where the server's
own log has such a line for the last attempt. Its `outcome` stays the lane's word.

## Send a finished run to the Hub

```bash
infergrade capability-index deliver --output index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard
```

`deliver` sends the report of a run made by hand to the Hub that this machine is paired with. The pairing's token goes to
that Hub alone, so another `--api-url` is refused before the report is made, unless you give a token for it in `INFERGRADE_HUB_TOKEN`
([the rule](experimental_worker.md#experimental-worker)). A redirect is not followed. The Hub shows it to its owner beside the results of jobs, marked as delivered by hand. It is experimental:
the Hub must have its capability index queue switched on for the owner's account. No other command uploads anything.

- **Index results are public once the Hub's public index is open.** Until then only your account can see them. Before anything is sent, `deliver` says so and waits for a yes. `--yes` says it in advance, for a script. Without a terminal and without
  `--yes` nothing is sent. It says: "This sends the report to InferGrade. Index results are public there once its public index is open; until then only your account can see it. Of a public result anyone can read its scores, the model file, how it was asked and the kind of
  machine, whatever it scored. Your name, this machine's name and the model's answers are never shown. The report also tells InferGrade which questions were answered right, by their place in the benchmark and without their text: that is used to compare runs and is not shown. For public runs, InferGrade may ask Hugging Face about the repository and revision in your report and check the file's digest and size to show its name. It cannot be deleted there, only retracted. To keep it to yourself, stop here:
  nothing was sent, and a run that is not delivered sends nothing."
- **A run that an earlier version began is sent without its model's file name and label.** An earlier version could take a part of a download address, and a key in it, for the file's name, and a
  name does not show that. So both are sent as `withheld`, and `deliver` says so. The link to the sampler's model card stays, because it is public by itself. The model's digest and every result are sent as they are, and nothing in the folder changes. A run of a file that Runner
  lists keeps its names.
- **The report is built again from the folder's records,** as `report` builds it. `index-report.json` is not trusted, and
  nothing is written into the folder. Only its time of writing is kept, if everything else in it is what the records say.
- **What is sent** is that report, in which a reason that names a folder, this machine or its user is replaced whole by fixed words, as in
  [a job's report](experimental_worker.md#what-is-sent-back), and a short description of the run: index, tier, protocol,
  sampler with its source, time limit, questions at once, the model's label and SHA-256, and where they apply the batch,
  which asking of it this was, and each benchmark's fixed `--reply-limit`. The same goes for a path or an account of another machine, after a run was copied
  here.
- **Not sent** is a folder that an index run is working in, one in which no benchmark has an answer, and one with a
  benchmark whose programs may still run. A run holds `.running.lock` in its folder. A version before this command
  held only the lock of the benchmark being asked, so such a run is not noticed while it grades or between two benchmarks.
- **A partial run is delivered** and says what it lacks. So does one that is not verified, that asked only some
  `--components`, that used `--reply-limit`, or that ran on a `--server-binary` of its own. Its marks go with it.
- **The Hub refuses what it cannot read:** a benchmark that runs only on request (BFCL, AutomationBench), a panel that is not
  the tier's or the batch's own, an index it does not know, or a report that does not add up. It answers in one sentence.
- **Twice is once.** The same run again gets the same result. After more of a run was asked, it is another report and
  another result.

It exits with 0 when the Hub has the report and with 2 when it was not sent or not taken, with one sentence that says why.

## Several models in one go

```bash
python3 scripts/capability_index_batch.py --models spark-x2.6-4b,minicpm5-15b-a2.5b,ornith-1.5-35b-a3b --tier-name complete
```

Runs the listed models in that order, each as an ordinary `capability_index.py run` in its own process with its
own log (`index-runs/<model>-<tier>.log`), and then compares them on one page (`index-runs/compare-<tier>.html`).
On a machine with two NVIDIA cards, two models that each fit one card run side by side as described above, and a
model that needs both cards runs alone when both are free. `--one-at-a-time` never runs two side by side, which
keeps the times usable as timing evidence. Ctrl-C stops every run in order, and the same command continues them,
each on the cards it began on. Only what this call's runs wrote is compared: a model that ends without an index,
or whose run was refused and left an earlier call's report in its folder, is named with the reason and left out.
As each model ends, one line says how: `complete, verified` when its index is verified, `complete, not verified:
GPQA Diamond (see its report)` with the benchmarks that lack it, and as before when the run has no full index or
was stopped.
Start it inside tmux: a lost terminal stops the runs in order too.

## Batches

A benchmark's questions are in one fixed order, and a batch is a stretch of it, of the size of the quick tier's
panel. The tiers are numbers of batches, and a short run can ask the next batch in place of the first one again:

```bash
python3 scripts/capability_index.py run  --model spark-x2.6-4b --batch next   # the lowest batch this setup still lacks here
python3 scripts/capability_index.py run  --model spark-x2.6-4b --batch 2      # that batch
python3 scripts/capability_index.py pool index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard-batch-2
```

| Benchmark | Batches | Standard tier | Order |
|---|---|---|---|
| GPQA Diamond, 198 | 50, 50, 50, 48 | batches 1 and 2 | the panel's hash order |
| MMLU-Pro, 200 | 50 × 4 | batches 1 and 2 | within its fourteen subjects, each batch holding every subject by its share |
| IFBench, 300 | 30 × 10 | batches 1 to 3 | its 30 first, then the other 270 by a hash |
| LiveCodeBench v6, 168 | 30 × 5 and 18 | batches 1 to 3 | the panel's hash order |
| tau2 retail, 114 | 12 × 9 and 6 | batches 1 to 3 | the panel's hash order |
| OpenAI MRCR, 98, shown | 24, 24, 24, 26 | batches 1 and 2 | the bin's hash order |

- **`--batch N`** goes with `--tier-name standard` and asks batch N of each benchmark of the quick tier. A benchmark whose
  questions are all in earlier batches is left out with a line, so later batches are shorter. OpenAI MRCR, which the
  quick tier does not ask, is asked when it is named: `--batch 2 --components mrcr`.
- **`--batch next`** looks at the run folders beside this run's own for finished runs of the same model label,
  sampler, mode and reply limits, and asks the lowest batch that they lack. Every setup starts at batch 1, so two
  models share the smaller of their two numbers of batches, whole, and are compared on them question by question.
- **After the last batch it begins again** at batch 1 with the next seed, in a folder of its own
  (`...-batch-1-round-2`), and says so. Such a repeat narrows nothing by itself: it is the one measurement of
  run-to-run variation, and the one check that a setup on another machine gives the same distribution of answers.
  `--batch 1 --seed 2 --output ...` asks a repeat by hand.
- **`pool RUN...`** reports the runs of one setup together, each question counted once, and writes nothing into the
  folders. Two runs are one setup when the model file, the mode, the sampler, what its sampling counts as, every reply limit in order, the context at the last one, the
  benchmark's tools with the kind of sandbox, for tau2 retail whether the model got its earlier reasoning back, the server's build and the benchmark's scoring version are the same. For a server given by `--server-binary` the build is the
  digest of its file and of the libraries beside it. A run whose records lack them, or name two servers, stays out of the pool. The scoring version is a
  number that the lane keeps by hand for each benchmark and changes only when a change can move a score. The digest
  of the lane's code is in every report for an audit and decides only for a run from before the lane recorded a
  scoring version. A run with another setup is left out with the part that differs.
- **Folders of two model files or two modes are refused,** whatever benchmarks they asked and in whatever order they
  are named: a pooled index is one model's.
- **tau2 retail is counted in a pool of 36 conversations,** as in the standard tier: its first three batches are,
  question for question, the standard tier's panel. That is the only reason for not counting that a pool lifts: a batch
  whose regrade gave other grades, or whose report its own files contradict (`disputed` in its row), stays out of the
  pool. A regrade that has not run or could not be done keeps nothing out.
- **A pooled interval narrows with batches, and not to nothing.** One setup asked twice on the same questions
  changed 14 to 23% of its grades, and new questions do not remove that. Every pooled report says so in one line.
- **A batch of a benchmark with categories is drawn within them.** A panel ordered by category gave batches of 70,
  13, 40 and 27% where the whole scored 37.5%. MMLU-Pro's batches are drawn within its subjects; the other panels
  are in a hash order, which holds no blocks.

[The design, its statistics and what real runs showed](capability_index_batches.md) has the evidence and what is
not built: a ledger of batches in a Hub, a pooled comparison of two models over several folders each, and batches
for the extension's tasks, BBEH mini, SciCode and AutomationBench. **No model has been asked a batch after the first.**

## Not here yet

- **A whole run of `candidate.16` with a real model.** The reply lengths behind `plan`, MMLU-Pro as a
  counted benchmark beside GPQA Diamond in one index, and every batch after the first are not yet run.
- **Re-asks with several at once, and one asking with the last limit, on real cards.** The tests ran them with a
  stand-in server; how many contexts a real card holds, and what a server does when it does not, is known from
  llama-server's own log and from one run that asked its re-asks alone ([Reply limits](#reply-limits)).
- **One server for every limit.** Each limit that asks something still starts the server once, seconds to a minute.
- **tau2 retail several at once.** Its harness has the option, but the customer model has one place and four processor
  threads, so conversations would wait for each other there. More places or threads would be another customer.
- **The extension on real hardware from this command,** Terminal-Bench 4.1 anywhere, and an automatic gate from the
  index's coding score, which is not planned.
- Weights by how well a benchmark separates models, in place of equal weights. It needs a fit of our own over 30
  to 60 models.
- A counted long-context benchmark. OpenAI MRCR is shown; LongBench v2's short bucket and MRCR v2 at longer
  lengths are the ones to assess.
- More than one trial of an extension's task, and its tasks in batches.
- LiveCodeBench in a container on x86-64, and in Linux's own sandbox on a Linux machine itself: see
  [what the lane verified](livecodebench.md#what-was-verified-and-what-was-not).
- AutomationBench as a counted benchmark for tool use. It runs on request today, and the definition names the four
  steps to a counted place ([above](#the-index-is-a-definition-file)).
- tau2 retail on its panels of 36 and 114. How the customer holds up over a whole panel is not known yet.
- A second tool-use domain. tau2-bench's telecom tasks are graded by code too, but their customer has tools of
  its own, which the lane does not handle.
- MRCR for models whose chat template refuses two user messages in a row (Gemma 2 and some Mistral models): the
  component then has no score, which the index does not need.
- A Hub that hands out batches by itself. A job of the experimental worker can name one (`batch`).
- More than one seed in one run.
