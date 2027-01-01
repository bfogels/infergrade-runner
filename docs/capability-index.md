# The capability index

One number for how capable a model file is, with an interval, from public benchmarks that unmodified public test tools ask
and grade. **Experimental:** the definition and the report's format can change.

It answers "what can this file do, run the way its makers intend?": at the highest reasoning effort that its maker documents,
with the sampler from the model's card. For "what does a smaller quantization cost?", use
[comparing setups](comparing-setups.md).

## Run it

```bash
infergrade capability-index plan --model spark-x2.6-4b      # what would be asked; starts nothing
infergrade capability-index run  --model spark-x2.6-4b      # the Standard tier
```

It runs on Apple Silicon Macs and on Linux x86_64. `run --help` lists the models that Runner knows. For any other GGUF file,
quote the sampler from its model card, with a link to the card at a fixed commit:

```bash
infergrade capability-index run --model /models/my-model-Q4_K_M.gguf \
  --sampler temperature=0.6,top_p=0.95,top_k=20 \
  --sampler-source https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md
```

From a checkout, `python3 scripts/capability_index.py` takes the same commands.

A paired machine that listens with `infergrade start` also takes [the index runs that you queue for it on the Hub](hub-jobs.md#capability-index-jobs).

**The first run downloads** about 1.2 GB of benchmark tools, the questions, the pinned llama-server, the model if it is a
listed one, and for the Complete tier a second model that plays a customer (2.6 GB). `plan` names what this machine still lacks. The
tools need Python 3.11 to 3.13. The [Linux server install](install.md#a-linux-server) and the desktop app bring one, but the
AppImage's cannot be used for them. There, and in a checkout, an older `python3` needs another one named: `--python
/usr/bin/python3.12`. The extra `automation_bench` needs Python 3.13, which none of them brings.

**The index has a llama.cpp build of its own,** apart from the one that Runner installs for other work. `infergrade doctor`
says whether that build has a server for your machine. Where it has none yet, `plan` and `run` say so and stop, unless you name a
server with `--server-binary`.

**It runs programs that the model wrote,** [in a sandbox](sandbox.md) and nowhere else. Without a sandbox or Docker, coding
is not measured, and the report says so.

**`--files <folder>`** puts the model and the server in a folder of yours, which has to be there. If it goes away or is replaced while they are
fetched, the run stops and writes nothing in its place.

**Stop and continue:** Ctrl-C stops within seconds, and the same command goes on. One folder holds one setup. To change
anything, choose another `--output`.

## Tiers

| `--tier-name` | GPQA Diamond | MMLU-Pro | IFBench | LiveCodeBench | tau2 retail | Interval of one score, about | Use it to |
|---|---|---|---|---|---|---|---|
| `standard`, the default | 50 | 50 | 30 | 30 | not asked | ±13 to 17 points | Get a first, broad number: 160 questions |
| `complete` | 100 | 100 | 90 | 90 | 36 | ±10 to 15 points | Cover all four categories: 416 questions |

- **A Standard index is an estimate,** because that tier asks no tool use. It can tell models apart that lie far from each
  other, and often not close ones.
- **Standard can grow into Complete.** `infergrade capability-index migrate <run> --tier-name complete` prints the commands that
  ask what is missing, and [`pool`](#add-to-a-run-in-batches) then reports the runs as one index.
- `--tier` takes the ids under which tiers are stored: `quick` for Standard and `standard` for Complete. So
  `--tier standard` alone could mean either, and is refused.

The questions of Standard took 79 minutes for a 4B model on one RTX 4090, measured with an earlier version of the index.
`plan` says what is known for your model and machine.

## What is counted

| Category | Counted | Extras, shown and never counted |
|---|---|---|
| Reasoning and knowledge | GPQA Diamond, MMLU-Pro | `bbeh_mini` |
| Context and instructions | IFBench | `mrcr` |
| Coding | LiveCodeBench | `scicode`, which needs Docker |
| Tool use | tau2 retail | `bfcl_single`, `automation_bench` |

Categories weigh the same, and so do the benchmarks inside one. [Benchmarks](benchmarks.md) says what each measures.
Add extras to either tier with `--extras mrcr,scicode=20`. `describe` lists their sizes.

**The extension** is Terminal-Bench, for models that do well on the index: `--extension terminal-bench-2.1:sample_12`. It
needs Linux with Docker, takes hours to a day, and is reported as its own number.

**The definition is a file,** `runtime/capability_index/capability-index-v0.2.json` today. `infergrade capability-index
describe` prints it. A published definition is never edited. A change is a new file with a new name. Every report names its
definition and that file's digest.

**Every version is kept in** `runtime/capability_index/index_history.json`: 0.1, the original benchmarks, which can still be
run, then 0.2, and 0.2.1 beside it. Scores of 0.1 and 0.2 are not comparable. The candidates and drafts on the way to 0.2 are listed there as development versions. A new definition needs an entry in it.

**Runs of an earlier definition** keep their own index and are never pooled with new ones. `migrate <run>` says what differs. v0.2 is the index.
The last definition before it can still be asked by hand, with `--index capability-index-v1.0-candidate.16 --tier quick`, and is no
longer taken as a Hub job.

**v0.2.1 is for model files where InferGrade could not establish the maker's settings** from the available records. It asks the questions of v0.2 and differs from it in one rule:
the model is asked with the sampler that the file's own header names (`general.sampling.*`), and what the header does not
name is switched off. Only a Hub job asks it, because the Hub looks for the makers' settings. A model file in JSON cannot ask it either, also not one that a job wrote. Runner
refuses a file that it lists, and one whose header does not name exactly the settings that the job quotes. The report says under
`settings_rule` where each setting is from, with the mark `file_settings`. Such a run is never a reference run, and is never
pooled or compared with a run of v0.2. A file whose header names no usable settings is asked with the defaults
of the pinned llama-server build, all seven sent with each request. They are on record in `runtime/llama_cpp_sampler_defaults.json`, read from
that build's source and held to its running server. The job names the build and the digest of its record, and the report repeats both, with the
mark `default_settings`. Another build or record is refused, also where the numbers are the same. So far the record was held to the Metal
server alone: a worker on CUDA or on a processor does not offer these defaults.

## How a model is asked

Every question with one reply is asked once, with room for 32,768 tokens, on every machine. Each reply of a tau2 conversation
may have 8,192. A reply that runs out is graded as it stands, and the report counts them.

**The limit matters.** One 4B model scored 48% on 50 GPQA Diamond questions at 8,192 tokens and 62% at 32,768.
`--reply-limit ifbench=8192` sets another limit for one benchmark, which is another measurement.

**Thinking.** Without an option, a model is asked at the highest effort that its maker documents. Before the first question,
Runner checks in a prompt that the server renders whether the setting took effect.

| Option | Use |
|---|---|
| `--thinking off`, or a level such as `low` | Ask another way. Some models have no off, and Runner then refuses it |
| `--thinking-levels low,high` with `--thinking-source <link>` | For a file that Runner does not list: the levels that its maker documents, the lowest first. `on` if there is only on and off |

Without the levels, such a file is asked at its chat template's default, and the report says so.

## Read the report

`index-report.txt` is for the terminal, `index-report.html` is one page that opens offline, and `index-report.json` is for
programs. They are in the run's folder, such as `index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard/`.

```
INDEX     51.9   (95% interval 46.4 to 57.4)   416 questions · all counted components of this tier
          Never answered, graded wrong: IFBench 12 of 90 replies
            Reasoning and knowledge     67.5   from GPQA Diamond, MMLU-Pro
            Context and instructions    50.0   from IFBench
            Coding                      40.0   from LiveCodeBench v6
            Tool use                    50.0   from tau2 retail
```

(Made-up numbers.)

- **The interval comes first.** It covers the choice of questions and the luck of this one run. Two models whose intervals
  overlap are not told apart by their indexes. [Compare them](#compare-models).
- **An asterisk means an estimate.** A counted benchmark is missing, and the report names it. Every Standard index has one.
- **`answered` and `ran out`** say how many replies reached an answer and how many hit the reply limit. 62% with 68%
  answered says something else about a model than 62% with all answered.
- **Verified** means that an offline regrade gave the same grades, no answer holds thinking text, and no prompt is known
  to have been asked again after a cancellation near the request time limit. The report counts such cancellations,
  without those that seem to come from a stopped run. That is a rule of thumb and cannot tell every stop. A score that is
  not verified is counted like any other, and the report says what is missing. Only a regrade that gave other grades, or a
  report that contradicts its own files, takes a score out. For programs, which are run again under time limits, other grades
  leave the score in and not verified.
- **By hand** lists what you set otherwise than the index does, such as a reply limit, a sampler or thinking off.
- **Time per question** says what half and nine in ten of the questions took, and how many were asked at once. Compare two such times only at
  the same number at once.
- **Many empty replies** may point to a fault in serving and not to the model.
- **LiveCodeBench has one standing limit.** Its test runner shares a process with the expected outputs, so a program could in
  principle pass without solving its problem. No independent regrade has checked the grades.
- **Never compare a score with a published one.** The report gives the reason for each benchmark: other questions, other
  prompts, several tries, or a stronger customer model.

The number belongs to this file, sampler, reply limits and setup. It says nothing about long agent tasks or long contexts.

`infergrade capability-index report --output <run>` writes the report of an older folder again in today's format. It asks nothing.

## Compare models

```bash
infergrade capability-index compare index-runs/model-a-v0.2-standard index-runs/model-b-v0.2-standard --html compare.html
```

It pairs the two models' answers question by question. A pair is called different only if the interval of the difference
excludes zero. "No clear difference" is the usual answer on the Standard tier. It also takes `index-report.json` files in
place of folders.

- With several models, the intervals are widened for the number of pairs.
- What cannot be compared is left out and named: another reply limit, customer model, kind of sandbox or scoring version.
- A Standard and a Complete run are compared on the questions that both asked. Their two index numbers are of different things.
- For two runs of one file, the settings in which they differ are named, such as the sampler, context, server build or seed.

`python3 scripts/capability_index_batch.py --models a,b,c`, from a checkout, runs several models one after the other, or one
on each card, and then compares them.

## Questions at once, and memory

A run asks as many questions at once as memory holds, up to 16, each with 40,960 tokens of context. That changes how long a
run takes, and not what is asked. With several at once a reply cannot be reproduced from its seed. `--slots` sets the number.

**On a Mac** the model shares its memory with everything else. A run counts only memory that no program needs, and keeps an
eighth of the Mac's memory, at least 2 GB, for the rest. Then it measures for a minute or two which number is fastest here, because one
more at once can make a server slower. It keeps that result for the next run, and `--measure-again` repeats it.

The number should also leave one reply enough time. A request that takes longer than an hour is given up, and its question may be asked
again from the start. So from the same speeds a run estimates how long a reply of the full limit takes, and passes over numbers at which
that comes near the hour. It is an estimate from a short measurement: a long reply can be slower and still run out of time. If even one at a time is too slow, it asks one at a time and says so. If the measurement fails, it is
made once more. After that the rounds that were completed decide, and without any the run asks one at a time.

- `plan` says how many fit now, and how many with other programs closed. It warns if a `--slots` number does not fit, or is
  too high for the time of one reply where this Mac has a kept measurement. The run still uses your number.
- If not even one fits, a run that you start goes on with a warning, and stops if memory becomes critical. With `--unattended`, as a
  [Hub job](hub-jobs.md#take-jobs) runs it, nothing is started.
- A run that you continue keeps its number, and waits up to 30 minutes for the memory it needs.

**On NVIDIA cards** the number comes from the cards' free memory. If it cannot be read, it is 4, or 2 for a file of 16 GB or more.
On a processor alone it is 1. Speed is not measured there, so the time of one reply is not checked.

**Other ways to save time**

- **One queue.** `--one-queue`, experimental, asks the benchmarks at one server that stays busy until the last question. It is
  the same measurement as an ordinary run. Each benchmark then has no time of its own.
- **Two cards, two models.** Give each run `--cards 0` or `--cards 1` and `--share-machine`. Scores stand. Times are then no
  evidence, and a slow program can miss a time limit.
- **Fewer benchmarks.** `--components gpqa_diamond,ifbench` asks only these, and the index is an estimate.
- **Time limit.** `--hours` is the most for one benchmark, 12 by default. A benchmark that reaches it has no score yet.

## Add to a run in batches

A Standard run can ask the next part of each benchmark in place of the same questions again:

```bash
infergrade capability-index run  --model spark-x2.6-4b --batch next
infergrade capability-index pool index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard-batch-2
```

`pool` reports runs of one setup together and counts each question once. The interval usually narrows, but not to nothing: the
same setup asked twice gives some other answers.

- **One setup** means the same definition, file, sampler, level of thinking, reply limits, context, KV cache types, server build, tools and kind of
  sandbox. The machine, the number at once and `--one-queue` may differ.
- `pool` takes the largest group of runs that match, and names the others with what differs. If no two match, it prints no index and ends
  with status 2.

## Send a run to the Hub

```bash
infergrade capability-index deliver --output index-runs/spark-x2.6-4b-q4_k_m-v0.2-standard
```

**Index results are public once the Hub's public index is open.** Until then only your account can see them. `deliver` says what is sent and
waits for your yes. `--yes` gives it in advance, for a script. A result can be retracted there and not deleted.

- **Anyone can then read** the scores, the model file, how it was asked and the kind of machine.
- **Sent and not shown:** which questions were answered right, by their place in the benchmark.
- **Not sent:** questions, replies, and a reason that names a folder, this machine or its user.
- **For public runs** InferGrade may ask Hugging Face about the model's repository in your report.

The machine has to be paired, and the Hub must have its experimental index queue switched on for your account. Sending the same run twice
changes nothing. A run that you do not deliver sends nothing. A folder that an earlier version began is sent without the model
file's name, unless Runner lists that file.

## Exit status

| Status | Meaning |
|---|---|
| 0 | Every counted benchmark that was asked has a score |
| 2 | Refused, or a counted benchmark has no score |
| 3 | Stopped. Also when a program that the model wrote may still be running: the message names the processes to check |

## Limits

- The times that `plan` starts from were measured with earlier candidates of the index.
- Equal weights are a choice and not a finding.
- One seed for each run.
- The index holds no benchmark that needs a long context.
