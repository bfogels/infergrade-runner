# Run the capability index (experimental candidate)

`scripts/capability_index.py` asks one model file the components of the capability index on this machine and
writes one report with an index number. It works from a plain checkout: no install, pairing, account or upload.

```bash
python3 scripts/capability_index.py plan --model spark-x2.6-4b --tier standard
python3 scripts/capability_index.py run --model spark-x2.6-4b --tier quick
python3 scripts/capability_index.py report --output index-runs/spark-x2.6-4b-q4_k_m-quick
python3 scripts/capability_index.py compare index-runs/model-a-quick index-runs/model-b-quick
```

`plan` shows what would be asked and changes nothing. `run` begins, or continues a run that was stopped.
`report` writes the report again from the saved runs.

Questions, prompts, answer reading and grading are the pinned public harnesses' own: EvalScope 1.16.0 for IFBench
and [MRCR](mrcr.md), Inspect 0.3.298 with inspect-evals 0.30.0 for MMLU-Pro, BBEH mini,
[SciCode](public_harness_lane.md#scicode) and [BFCL single-turn](bfcl_single_turn.md). The command starts the pinned llama-server,
hands each panel to the [public benchmark lane](public_harness_lane.md), has every finished panel graded again
offline, and adds up what the lane reports. It holds no prompt, parser or scorer.

## On the two-GPU Linux server

Paste into Bash, best inside tmux. [Packet A](server_packet_a.md) has already shown that the cards, the driver and
the pinned server work there.

```bash
(
  set -e
  mkdir -p "$HOME/infergrade-4090" && cd "$HOME/infergrade-4090"
  if [ -d runner-index ]; then git -C runner-index pull --ff-only; else
    git clone --branch develop-claude https://github.com/bfogels/infergrade-runner.git runner-index; fi
  python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier quick
)
```

The first call fetches about 1.2 GB of benchmark tools, 0.2 GB of MRCR conversations, the pinned server (0.8 GB)
and the model. Then it works through the components, the quickest first and BBEH mini last, writes the report
anew after each, and prints it at the end. Results are in `~/infergrade-4090/index-runs/<model>-<tier>/`:
`index-report.txt` to read in the terminal, `index-report.html` as one page with charts that opens anywhere without a
network, and `index-report.json` for programs. Questions, replies and logs stay in
`runs/<component>/private/`.

**Python.** The command itself runs under the system's `python3`, 3.9 or later. The benchmark tools are another
matter: they are installed once, into an environment of their own, and need Python 3.11 to 3.13 (3.12 or 3.13 for
Terminal-Bench). The command looks for one: the Python it runs under, then `python3.13`, `python3.12` and
`python3.11` on the PATH. Stock Ubuntu 22.04 has only 3.10. There, install a newer Python beside it, which need
not become the system's `python3`, and name it:

```bash
python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier quick --python /usr/bin/python3.12
```

Where `uv` is not installed, that Python also has to be able to make a virtual environment, which Debian and
Ubuntu keep in a package of its own (`python3.12-venv` for Python 3.12). The command checks all of this before it
makes a folder or fetches anything, and says in one sentence what it found and what will do. Once the tools are
installed, later calls need no `--python`. `capability_index_batch.py` takes `--python` too and hands it to every
run.

Start with `--tier quick`. Its report gives the hours that `standard` and `full` would take for this model
on this machine, from the time per question it just measured. That figure covers the components that ran: a run
without Docker says nothing about SciCode's time.

### Two models at once, one on each card

A model that fits one card leaves the other idle. Two runs can share the machine if each gets its own card and
says so. In two tmux windows:

```bash
python3 runner-index/scripts/capability_index.py run --model spark-x2.6-4b --tier standard --cards 0 --share-machine
python3 runner-index/scripts/capability_index.py run --model minicpm5-15b-a2.5b --tier standard --cards 1 --share-machine
```

Each such run keeps its harnesses in its own folder, about 1.2 GB more, because one folder serves one run at a
time. Scores are not affected. Times and tokens per second are no timing evidence, since the two runs share the
processor and the disk, and the report says so. Without `--share-machine` a run waits up to 30 minutes for the
machine to be free and then ends; the same command continues it later. Terminal-Bench never runs beside another run. A model that needs both
cards runs alone.

## The index is a definition file

`runtime/capability_index/<index name>.json` is the index: its four categories and the question each answers, the
benchmarks in each, whether a benchmark is counted or only shown and why, its reply limit, context and floor, and the
panel each tier asks. The run reads it and holds no list of its own. `describe` prints it as a tree:

```bash
python3 scripts/capability_index.py describe
```

Benchmarks age: models reach the top of them, or learn their questions. So a benchmark can be replaced without
touching the rest. A change is a new file with a new index name, never an edit, and every report carries the name
and the file's sha256. The file also states when a benchmark is taken in (cited in current model cards, room at both
ends, one machine without the network, graded by code by an unmodified public harness, affordable, no prompt or
scorer of our own) and when it is retired. A retired benchmark stays as a diagnostic for one version, so the old
and the new number can be set side by side.

## Tiers

A tier is a time budget. Every panel is fixed, and each is a draw from the same benchmark by a hash or by even
shares per task, never by what a model answered. The standard panels are parts of the full ones. Of the quick
panels, MRCR's and BFCL single-turn's are the start of the standard ones, IFBench's and BBEH mini's lie inside
the full panels, and MMLU-Pro's and SciCode's are draws of their own.

| Tier | IFBench | MMLU-Pro | BBEH mini | MRCR | SciCode | BFCL single-turn | Interval of one score, about | What it is for |
|---|---|---|---|---|---|---|---|---|
| `quick` | 30 | 28 | 46 | 24 | 6 problems, 23 steps | 40 | ±15 to 20 points | Does it run, how long are the replies, how fast is it. Not for comparing models |
| `standard` | 100 | 200 | 115 | 48 | 20 problems, 83 steps | 120 | ±7 to 13 points | A usable first number |
| `full` | 300 | 1,000 | 460 | 98 | 59 problems, 268 steps | 359 | ±3 to 9 points | The complete planned panels |

**What a run in hours gives up.** The tiers ask 191, 666 and 2,485 questions. That is a sample of each
benchmark, not the benchmark: MMLU-Pro alone has over 12,000 questions. For a small model the plan is about
1.3, 3.9 and 14 million tokens, which is 0.7, 2 and 8 hours at 500 tokens a second and five times that at 100.
Asking every question of every benchmark, and the agent benchmarks that public indexes add, would take one
consumer card days to weeks. The price of the sample is the interval in the table. Every score is printed with
its interval, and a difference between two models that lies inside it is not a finding.

The mid-sized panels `ifbench-100-v1` and `bbeh-mini-115-v1` are chosen from the complete ones by a hash of each
item's id, BBEH with five questions in each of its 23 tasks (`scripts/capability_index_panels.py`).
`mmlu-pro-compare-200-v1` is the first 200 of the fixed order of `mmlu-pro-compare-1000-v1`. MRCR is OpenAI's
set with 8 needles in conversations of 16,385 to 32,768 tokens, 98 in all, in a fixed hash order; the smaller
tiers take its first 24 and 48. SciCode's standard tier is the first 20 of the 59 problems of `scicode-59-v1`,
which are in a hash order too; the quick tier's 6 problems are not among them. BFCL single-turn takes the first
4, 12 or 40 items of each of its ten categories in one hash order, so each tier's panel is the start of the next.
Two categories have fewer than 40 items, which makes the largest panel 359.

**SciCode needs Docker**, because the model's code is tested in a container without network. Where Docker is
not running, the command says so, leaves SciCode out, and the report shows coding as not measured. Its first
use fetches 1 GB of test data and builds the container. `--components ifbench,mmlu_pro` runs only some. With
`--terminal-bench` or `--tool-use-diagnostic`, name `terminal_bench` or `bfcl` in that list too: a flag and the
list have to agree, and the command says so if they do not.

How long a tier takes depends mostly on how much a model writes while it thinks, which differs fourfold between
models of similar size. `plan` prints a rough guess, and the quick tier replaces it with a measurement.

## What every run uses

| | |
|---|---|
| Mode | `reference_v1`: thinking on, with the sampler that the model's card names. One seed (`--seed`, 1 by default) |
| Reply limit | IFBench 16,384 tokens, MMLU-Pro 8,192, BBEH mini 16,384, MRCR 8,192, SciCode 16,384 for each step, BFCL single-turn 8,192. See below. `--reply-limit ifbench=32768` changes one |
| Context | The reply limit plus 8,192 tokens for the question, rounded up to a multiple of 1,024, for each question in progress. BFCL single-turn: at least 16,384, which its panels ask for. MRCR: the reply limit plus 1.2 times its longest conversation, about 47,000 tokens. SciCode: 49,152, for a whole problem with all its steps |
| At once | `--slots`: 4 questions at a time on NVIDIA cards (2 for a file of 16 GB or more), 1 elsewhere. The harness's own option, nothing else changes. MRCR's long conversations, SciCode's problems and BFCL's requests are always asked one at a time |
| Cards | `--cards 0` or `--cards 0,1`. Each listed model has its own default: the 35B model takes both cards |
| Time | `--hours`: at most 12 for one component. A run that reaches it has no score |

**Several questions at once** shorten a run without changing a question, a limit or a score rule. They cost one
thing: a reply can no longer be reproduced from its seed, because the server batches differently each time.
`--slots 1` gives that back and takes proportionally longer.

Each question in progress needs its own context on the cards. When the server cannot load the model for the number
asked, the run tries that component again with half as many, down to one, and the report names the components
that were asked fewer at once. Their scores are untouched and their times are longer.

**Reply limits.** A small limit saves time and can cost right answers; a large one mostly pays for replies that
never end. On the earlier 16,384-token runs of three small models on this lane's short panels:

| Panel | Right answers that needed more than 8,192 tokens | Replies that ran to 16,384 without an answer |
|---|---|---|
| MMLU-Pro, 28 questions, 3 models | 0 of 57 | 9 of 84, none right |
| IFBench, 30 questions, 2 models | 6 of 39 | 6 of 60, none right |

So MMLU-Pro gets 8,192 and IFBench 16,384. The other limits rest on one small model so far, LFM3-1.7B with
thinking on, on the quick panels:

| Panel | What the limit did |
|---|---|
| BBEH mini, 46 questions, at 16,384 | 32 replies cut off. Of the 14 that ended, 5 were right, and 4 of those 5 needed more than 8,192 tokens |
| SciCode, 23 steps, at 8,192 and at 16,384 | At 8,192: 12 steps cut off, 6 passed. At 16,384: 3 cut off, 9 passed, in 42 minutes instead of 32 |
| MRCR, 24 conversations, at 8,192 | 9 cut off. The 15 replies that ended scored 0.10 on average, below the 0.19 of repeating a wrong answer |

The cut-off replies on BBEH mini and SciCode are not loops. Read one by one, they are step-by-step work on tasks
that are long by design, and they repeat themselves no more than the replies that ended. So BBEH mini keeps
16,384, which is already most of a run's time for a small model, and SciCode gets 16,384 for each step. MRCR
keeps 8,192: its longest answer has 867 tokens, and this model failed with or without the limit. A larger
model may need less. Every report prints the same table for its own run:
how many replies passed and ended within 1,024, 2,048 … tokens. That shows whether a limit was too small (many
replies cut off) or could be smaller (nothing gained in the last step) without a second run.

## Terminal-Bench, on request

```bash
python3 scripts/capability_index.py run --model spark-x2.6-4b --tier standard --terminal-bench sample_12
```

`--terminal-bench` adds [Terminal-Bench 2.1](agent_tasks.md) to the coding category: `sample_12`, `sample_30`,
`all` (89 tasks) or one task's name. Harbor starts each task in its own container, its Terminus 2 agent works
there with the model, and the task's own tests decide. It is in no tier because of its cost: a task runs until
it is done or its own time is up, from 15 minutes to hours, one task at a time. Small models pass few tasks
or none. It needs Linux on x86_64 with Docker, and about 30 GB of free disk for task images.

- The score is the share of tasks whose tests passed, out of all scheduled tasks. A task that ended without
  its tests running counts as not passed, as in Harbor's own result, and the report says how many there were.
  The agent-tasks lane itself is stricter and gives such a run no score at all.
- A run that was stopped, or that has tasks left, has no score. The same command continues it.
- Tasks are graded once, in their containers. There is no offline regrade, and the report says so.
- **This path has not run on real hardware from this command yet.** The lane under it ran one task on a Mac
  under emulation. Treat the first run as a test of the path.

## Tool use

**No tool-use benchmark is counted yet, so the index has three categories.** Every tier asks BFCL single-turn
and shows its score beside the index. Until `candidate.2` it was counted. It is not any more, because it does not
tell models apart: on the benchmark's own leaderboard (April 2026) a 1.7B model has 83% of the classic single
requests and the best model 91%, and our quick panel gave a 1.7B model 82.5%. Model cards of 2026 cite τ²-bench,
or BFCL as a whole with its multi-turn and agentic parts, and not single requests alone.

[BFCL single-turn](bfcl_single_turn.md) is one request with tools on offer and one reply. The harness
offers the tools through the server's own tool-calling interface and compares the model's calls with the
benchmark's answer key, with its copy of the authors' matcher. There are ten categories: one call, a choice
among several tools, several calls at once, their live-data versions, and two in which no tool fits. The quick
and standard panels take the same number of items from each. The full panel takes 40 from each, and all 16 and
23 of the two that have fewer.

- **A model that never calls a tool scores 20%** (22.3% on the full panel), because in those two categories no
  call is the right reply. The report draws that floor and says when a score is not clearly above it.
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

Four files are listed with their digest and the sampler from their card: `lfm3-1.7b`, `spark-x2.6-4b`,
`minicpm5-15b-a2.5b` and `ornith-1.5-35b-a3b`, all Q4_K_M.

Any other GGUF file on the machine takes its sampler on the command line, quoted from its model card:

```bash
python3 scripts/capability_index.py run --model /models/my-model-Q4_K_M.gguf --tier quick \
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

Give `"url"`, `"sha256"` and `"bytes"` in place of `"path"` to have the file fetched and checked. The sampler has
to be quoted from the model card at a fixed revision: settings the card does not name are switched off, not left
to the server.

## The report

The layout, with made-up numbers:

```
INDEX     62.1*  (95% interval 56.2 to 68.3)   all counted components of this tier
          * Estimated: the mean of what was measured stands in for the whole. Not measured: Tool use (no counted benchmark yet)
          Shown beside the index and never counted: BFCL single-turn 82.5%
          Mean of 3 of the draft index's 4 categories, each the mean of its components:
            Reasoning and knowledge     62.4   from MMLU-Pro, BBEH mini
            Context and instructions    49.1   from IFBench, MRCR
            Coding                      74.7   from SciCode   (not in this run: Terminal-Bench)
            Tool use                       -   not measured (no counted benchmark yet). Diagnostic only, not counted: BFCL single-turn 82.5%
          Compare it only with an index from the same tier and the same components.

component        panel                        score    95% interval questions  cut off   med.tok     time    tok/s  state
IFBench          ifbench-100-v1               50.0%    40.4 to 59.6       100       11      3000   41 min    191.1  ok
...
BFCL single-turn bfcl-single-turn-120-v1      82.5%    74.7 to 88.3       120        0       420   10 min     84.0  diagnostic, not counted

Read before using a score:
  BBEH mini        14 of 115 replies were cut off at 16,384 tokens, so the reply limit may decide this score; of the 101 that ended on their own, 63 passed
  BFCL single-turn a diagnostic, shown and never counted in the index: it does not tell models apart. ...

Would a smaller reply limit have changed the score? Points earned by replies that ended within N tokens
(right answers, or for MRCR the sum of its scores):
  IFBench          1024: 3  2048: 9  4096: 21  8192: 44  16384: 50   (limit used: 16,384, cut off there: 11, points they earned: 0)
...
This report is experimental and stays on this machine: nothing uploads it.
```

- **The index number** is the mean of the measured categories of the [draft index](index_components.md), each
  category the mean of its counted components. The draft has four categories of equal weight:
  reasoning and knowledge (MMLU-Pro, BBEH mini), context and instructions (IFBench, MRCR), coding (SciCode where
  Docker runs, and Terminal-Bench on request) and tool use. Tool use has no counted benchmark yet: BFCL
  single-turn is asked and shown beside the index (see [Tool use](#tool-use)). Without Terminal-Bench the number
  says nothing about agentic coding.
- **An asterisk marks an estimated index.** The index is meant to cover four categories. Where one could not be
  measured (Docker is not running, a model did not fit, a component was left out, or tool use, which has no
  counted benchmark yet), the number is the mean of the categories that were measured and carries `*`, and the line
  below it names what is missing and why. It stands in for the whole only if the model is about as good at what
  was not measured. Because tool use has no counted benchmark, every index of this version is an estimate.
- **The words after the interval say what the index holds,** and count only counted components: "all counted
  components of this tier", or "4 of the tier's 5 counted components. Not in this run: SciCode", with
  Terminal-Bench named apart when it was asked for. Diagnostics have lines of their own: what is shown beside the
  index, a diagnostic that did not finish, a diagnostic of the tier that is not in the run.
- **A component without a score is named, never counted as zero.** The text report then says `PARTIAL: missing`
  and the components; the page names them under the index ("Without a counted score here").
- **Without any counted component there is no index,** and the report says why for each one: "none: no component
  is counted (BFCL single-turn: a diagnostic; IFBench: thinking text inside 3 answers)".
- **SciCode's score is the share of steps passed,** with the scientists' background text on, as in the lane. Whole
  problems are the sample, so its interval is wide: 6 problems say almost nothing. Compare two index numbers
  only when both come from the same tier and the same components.
- **The interval of a score** treats each question as one draw of the model. So it covers the choice of
  questions and the luck of this one run together, and one seed is enough for it to be valid. Earlier runs
  changed 5 of 28 grades between two seeds on the short MMLU-Pro panel; that spread is inside such an interval.
  More seeds or more questions narrow it. A pass-or-fail score has Wilson's interval, also at 0% and 100%: none
  of 46 right does not prove that the true share is zero. MRCR's mean of scores has the spread of its
  conversations with Student's t. SciCode has the lane's interval from resampling whole problems where at least
  ten problems have a passed step, and otherwise the spread of its problems with Student's t, which for the 6
  problems of the quick tier reaches 2.57 standard errors where a large sample needs 1.96.
- **The interval of the index is put together from the intervals of the rows and from nothing else.** The
  distance from each score down to the low end of its interval is weighted, squared and added, and the root is
  the index's distance down; the same upwards. So an index of one component has exactly that component's
  interval, and an index of scores near 0% reaches further up than down.
- **The page draws a spider chart:** one spoke for each benchmark from 0 to 100%, the model's scores as an
  outline, each floor as a short dashed tick across its spoke, a gap where a benchmark was not measured. A score
  that is not in the index is labelled "not counted", whatever the reason. A comparison draws up to three models
  on it. It shows the shape at a glance and no intervals, so it decides nothing: with 30 questions a spoke is
  uncertain by 15 to 20 points. The rows with intervals below it, and for several models the differences on the
  same questions, are where a conclusion comes from.
- **`state`** is `ok` when the run finished and the offline regrade gave the same grades. A regrade that gave
  other grades takes the component out of the index (`NOT COUNTED`), with its score still shown. A regrade that
  could not run leaves the score counted and says so beside it. A run that did not finish has no score, and
  `state` says why. A finished component is regraded once, not again on every continued call.
- **"Read before using a score"** lists what makes a score doubtful in this run:
  - thinking text left inside answers. EvalScope then grades it as part of the answer. Above 1% of the replies the
    component is shown but not counted in the index: on the 30 questions of the quick tier that is one reply;
  - more than 10% of replies cut off at the reply limit;
  - a score that is not clearly above guessing. Guessing scores 8.4% on BBEH mini, and repeating any one of
    MRCR's eight answers scores about 19%. For MMLU-Pro the report uses 11.2%, which is what guessing scores on
    the 1,000 questions of the full tier. On the standard tier's 200 it is 11.6% and on the quick tier's 28 it is
    12.9%, because the panels differ in how many choices their questions have; the report does not tell them
    apart yet;
  - replies in which the harness could not read an answer. Inspect's MMLU-Pro reader wants a last line of the
    form `ANSWER: B` and counts anything else as wrong, also a right answer in bold or in a box;
  - SciCode steps that passed although their code can end the program before the tests run, and steps stopped
    by the 5-minute test clock;
  - no thinking in any reply although it was switched on.
- A score belongs to this model file, this sampler, this reply limit and this one draw. It is not comparable with
  published numbers: IFBench's authors run at temperature 0, and Inspect's MMLU-Pro asks without worked examples
  and reads answers differently from the benchmark's authors.
- **A report is experimental and stays on this machine.** `index-report.json` says so at its top
  (`"experimental": true`, `"publishable": false`), and the text report and the page end with that line. Nothing
  uploads a report.

## Comparing models

```bash
python3 scripts/capability_index.py compare index-runs/model-a-standard index-runs/model-b-standard index-runs/model-c-standard --html models.html
```

Prints the models in the order of their index, each score with its interval, and for every pair the difference
on the same questions: for the index and for each component, with an interval and how many questions only one
of the two got right. A pair counts as different only when that interval excludes zero. Otherwise it says "no
clear difference", which is the usual answer on the quick tier. `--html` writes the same as one page with the
models as rows on one scale, and `--json` the differences for programs.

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
- **It refuses runs that are different measurements:** another tier or mode, or for a component that two runs
  both have another panel, another reply limit or another most number of Terminal-Bench turns. Every run is
  checked against every other, whatever the order they are named in.
- **Runs that count different components** are compared on what all of them count: each index is taken again
  over those components and the table says so. A score that is shown and not counted in a model's index carries
  a dagger, and a component that a model did not run or has no score for is shown as missing. Both are left out
  of all differences.
- **Runs that share no counted component** get no index side by side: the components are shown, no index for
  any run, and one sentence says why. The exit code is 2.

Each question's difference is one draw of both models, so its interval holds the choice of questions and the
run-to-run luck of both.

## Stopping and continuing

Ctrl-C once stops in order within seconds, and so does `kill` (SIGTERM), also while the command fetches, prepares
or waits. The same command continues: finished replies are kept. A component whose server or harness broke down
is continued from its saved replies twice more within the same call. If another benchmark or model server is
running, the command waits up to 30 minutes for it to end, and then ends itself.

To change the setup (model file, label, sampler, seed, slots, cards, tier, server, reply limits, `--hours` or the
most turns of a Terminal-Bench task), choose another `--output`: one folder holds one setup, and the command
refuses to mix two. It also refuses a folder whose tier now names another panel for a component, and a saved run
that asked another panel than the run does is shown as a problem of that component, with no score.

The command ends with 0 when the index is complete, with 2 when it is not or when the command refuses, and with 3
when it was stopped. A
diagnostic beside a complete index does not change that: if it did not finish, the last line says "complete; a
diagnostic did not finish" and names it. A folder continued by a later version of the command names, for each
component, the version that asked it, in the text report and on the page.

## Several models in one go

```bash
python3 scripts/capability_index_batch.py --models spark-x2.6-4b,minicpm5-15b-a2.5b,ornith-1.5-35b-a3b --tier standard
```

Runs the listed models in that order, each as an ordinary `capability_index.py run` in its own process with its
own log (`index-runs/<model>-<tier>.log`), and then compares them on one page (`index-runs/compare-<tier>.html`).
On a machine with two NVIDIA cards, two models that each fit one card run side by side as described above, and a
model that needs both cards runs alone when both are free. `--one-at-a-time` never runs two side by side, which
keeps the times usable as timing evidence. Ctrl-C stops every run in order, and the same command continues them,
each on the cards it began on. Only what this call's runs wrote is compared: a model that ends without an index,
or whose run was refused and left an earlier call's report in its folder, is named with the reason and left out.
Start it inside tmux: a lost terminal stops the runs in order too.

## Not here yet

- A tool-use benchmark that can be counted. BFCL single-turn does not tell models apart, and BFCL multi-turn's
  checker can fail good conversations, so both are diagnostics. τ²-bench, which the pinned harness ships, is the
  candidate under test.
- Terminal-Bench inside a tier, and more than one trial per task.
- MRCR for models whose chat template refuses two user messages in a row (Gemma 2 and some Mistral models): the
  component then has no score and the index is marked `PARTIAL`.
- More than one seed, to narrow the intervals.
- A floor for each MMLU-Pro panel. The run can take one from the definition (`floor_by_panel`); the current
  definition names one floor, that of the full panel.
- Sending the report to the Hub.
