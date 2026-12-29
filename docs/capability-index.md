# The capability index

One number for how capable a model file is, with an interval, from public benchmarks that unmodified public test tools ask
and grade. **Experimental:** the definition and the report's format can change.

It answers "what can this file do, run the way its makers intend?": thinking on, with the sampler from the model's card.
For "what does a smaller quantization cost?", use [comparing setups](comparing-setups.md).

## Run it

```bash
infergrade capability-index plan --model spark-x2.6-4b --tier quick      # what would be asked; starts nothing
infergrade capability-index run  --model spark-x2.6-4b --tier quick
```

`run --help` lists the models that Runner knows. For any other GGUF file, quote the sampler from its model
card, with a link to the card at a fixed commit:

```bash
infergrade capability-index run --model /models/my-model-Q4_K_M.gguf --tier quick \
  --sampler temperature=0.6,top_p=0.95,top_k=20 \
  --sampler-source https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md
```

From a checkout, `python3 scripts/capability_index.py` takes the same commands.

**The first run downloads** about 1.2 GB of benchmark tools, the questions, the pinned llama-server (up to 0.8 GB), and
from the standard tier on a second model that plays a customer (2.6 GB). It needs Python 3.11 to 3.13 for the tools. If your
`python3` is older, name one with `--python /usr/bin/python3.12`.

**It runs programs that the model wrote,** [in a sandbox](sandbox.md) and nowhere else. Without a sandbox or Docker, coding
is not measured, and the report says so.

**Stop and continue:** Ctrl-C stops within seconds, and the same command goes on. One folder holds one setup. To change
anything, choose another `--output`.

## Tiers

| Tier | GPQA Diamond | MMLU-Pro | IFBench | LiveCodeBench | tau2 retail | Interval of one score, about | Use it to |
|---|---|---|---|---|---|---|---|
| `quick` | 50 | 50 | 30 | 30 | not asked | ±13 to 17 points | See that it runs, and how fast. Not to compare models |
| `standard` | 100 | 100 | 90 | 90 | 36 | ±10 to 15 points | Get a usable first number |
| `full` | 198 | 200 | 300 | 168 | 114 | ±6 to 9 points | Get the narrowest interval |

On one RTX 4090 a quick run took 81 minutes for a 4B model and about 45 for a 1.7B model. `plan` estimates yours. After a
run, the report says how long the other tiers would take.

## What is counted

| Category | Counted | Shown, never counted |
|---|---|---|
| Reasoning and knowledge | GPQA Diamond, MMLU-Pro | BBEH mini (full tier) |
| Context and instructions | IFBench | OpenAI MRCR (standard and full tiers) |
| Coding | LiveCodeBench | SciCode (full tier, needs Docker) |
| Tool use | tau2 retail | On request: `--bfcl-single-turn`, `--tool-use-diagnostic`, `--automation-bench 12` |

Categories weigh the same, and so do the benchmarks inside one. [Benchmarks](benchmarks.md) says what each measures.

**The extension** is Terminal-Bench, for models that do well on the index: `--extension terminal-bench-2.1:sample_12`. It
needs Linux with Docker, takes hours to a day, and is reported as its own number.

**The definition is a file,** `runtime/capability_index/capability-index-v1.0-candidate.16.json` today. `infergrade
capability-index describe` prints it. A published definition is never edited. A change is a new file with a new name, whose
`changes` says what is different. Every report names its definition and that file's digest.

## Read the report

`index-report.txt` is for the terminal, `index-report.html` is one page that opens offline, and `index-report.json` is for
programs. They are in `index-runs/<model>-<tier>/`.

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
- **An asterisk means an estimate.** A counted benchmark is missing, and the report names it. Every quick index has one,
  because that tier asks no tool use.
- **`answered` and `ran out`** say how many replies reached an answer and how many hit the reply limit. 62% with 68%
  answered says something else about a model than 62% with all answered.
- **Verified** means that an offline regrade gave the same grades and no answer holds thinking text. A score that is not
  verified is counted like any other, and the report says what is missing. Only a regrade that gave other grades, or a
  report that contradicts its own files, takes a score out.
- **Many empty replies** may point to a fault in serving and not to the model.
- **Never compare a score with a published one.** The report gives the reason for each benchmark: other questions, other
  prompts, several tries, or a stronger customer model.

The number belongs to this file, sampler, reply limits and setup. It says nothing about long agent tasks or long contexts.

## Compare models

```bash
infergrade capability-index compare index-runs/model-a-standard index-runs/model-b-standard --html compare.html
```

It pairs the two models' answers question by question. A pair is called different only if the interval of the difference
excludes zero. "No clear difference" is the usual answer on the quick tier.

- With several models, the intervals are widened for the number of pairs.
- What cannot be compared is left out and named: another reply limit, customer model, kind of sandbox or scoring version.
- The tiers use different [reply limits](#reply-limits), so between a quick and a standard run most benchmarks are left out.
  Compare runs of one tier.

`python3 scripts/capability_index_batch.py --models a,b,c --tier standard`, from a checkout, runs several models one after
the other, or one on each card, and then compares them.

## Reply limits

A thinking model can run out of tokens before it answers. So single-reply benchmarks begin with 8,192 tokens and ask again,
with more room, only what ran out. Where the cards have room for it, the quick tier asks once with its last limit.

| Tier | Limits |
|---|---|
| quick | 8,192, then 32,768 |
| standard | 8,192, 32,768, 65,536 |
| full | 8,192, 16,384, 32,768, 65,536 |

Conversations and SciCode keep one fixed limit, and OpenAI MRCR and BBEH mini stop at 32,768. The report shows the score at
each limit. `--reply-limit ifbench=32768` asks one benchmark with one fixed limit, which is another measurement.

## Speed up a run

- **Questions at once.** On NVIDIA cards a run asks as many as the memory holds, up to 16, and elsewhere one. `--slots`
  sets the number. With several at once a reply cannot be reproduced from its seed.
- **Two cards, two models.** Give each run `--cards 0` or `--cards 1` and `--share-machine`. Scores stand. Times are then no
  evidence, and a slow program can miss a time limit.
- **Fewer benchmarks.** `--components gpqa_diamond,ifbench` asks only these, and the index is an estimate.
- **Time limit.** `--hours` is the most for one benchmark, 12 by default. A benchmark that reaches it has no score yet.

## Add to a run in batches

A short run can ask the next part of each benchmark in place of the same questions again:

```bash
infergrade capability-index run  --model spark-x2.6-4b --batch next
infergrade capability-index pool index-runs/spark-x2.6-4b-q4_k_m-quick index-runs/spark-x2.6-4b-q4_k_m-quick-batch-2
```

`pool` reports runs of one setup together and counts each question once. The interval narrows, but not to nothing: the same
setup asked twice gives some other answers. Runs with another file, sampler, reply limits, server build or sandbox are left
out and named. **No model has been asked a batch after the first yet.**

## Send a run to the Hub

```bash
infergrade capability-index deliver --output index-runs/spark-x2.6-4b-q4_k_m-quick
```

This sends the report, without questions, replies or paths, to the Hub that the machine is paired with. The Hub must have its
experimental index queue switched on for your account. Sending the same run twice changes nothing.

## Exit status

| Status | Meaning |
|---|---|
| 0 | Every counted benchmark that was asked has a score |
| 2 | Refused, or a counted benchmark has no score |
| 3 | Stopped. Also when a program that the model wrote may still be running: the message names the processes to check |

## Limits

- The standard and full tiers have not been run to the end with the current definition.
- Equal weights are a choice and not a finding.
- One seed for each run.
- The index holds no benchmark that needs a long context.
