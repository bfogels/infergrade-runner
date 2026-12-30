# Benchmarks

Runner has two sets of benchmarks. They run and read differently, and their scores do not mix.

| Set | What it is | Run with |
|---|---|---|
| [Standard checks](#standard-checks) | The checks of an ordinary run, which the Hub shows | `benchmark-local`, `start`, `run` |
| [Public benchmarks](#public-benchmarks) | Unmodified public test tools ask and grade. Experimental | `public-benchmark`, `agent-tasks`, `capability-index` |

**Do not put a score from here beside a published one** without checking how that one was made. Often only a part of the
questions is asked, and prompts, samplers, reply limits and thinking differ.

## Standard checks

Four groups: **assistant**, **coding**, **reasoning**, and **speed and fidelity**. The
[catalog](reference/benchmark-catalog.md) lists every check with its weight, usual time and limits.
`infergrade show-capabilities` prints it.

- **Short checks give thin evidence.** They help you choose a setup on your machine. Reference checks take longer, so choose
  them on purpose.
- **A check with weight 0 is a diagnostic.** It is shown and never counted.
- Three scores are made from the weighted checks, one each for assistant, coding and reasoning.
  [How they are made](local_capability_score.md) says when no score appears. There is no overall score.
- Checks that run code need Docker.

### The model's own chat format

Older generation settings know the format of a few model families only. Other models are
asked to continue raw text and can score far too low. For those, set

```yaml
overrides:
  generation_preset: model_chat_template_v1
```

or `--generation-preset model_chat_template_v1`. It uses the template inside the model file, asks for thinking to be off,
samples greedily, and runs only natively with llama.cpp. **Do not upload these results or compare them with ones made with
older settings:** the Hub does not keep them apart yet. The checks `ifbench_v1` and `ifstruct_v1` need this preset.

## Public benchmarks

```bash
infergrade public-benchmark prepare --panel gpqa-diamond-50-v1        # the only step that uses the network
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one                 # grade the saved replies again
```

A **panel** is a fixed list of questions, chosen by a written rule before any model ran.
[The benchmark lane](../runtime/public_harness/README.md) has the request file, the checks and the report. For one number
over several of these, use the [capability index](capability-index.md).

| Benchmark | Measures | Panels | In the index |
|---|---|---|---|
| [GPQA Diamond](../runtime/public_harness/gpqa_diamond/README.md) | Hard science questions | 50, 100, 198 | Counted |
| [MMLU-Pro](../runtime/public_harness/mmlu_pro/README.md) | Knowledge and reasoning in 14 subjects | 28; 200, 350, 700, 1,000 | Counted |
| [IFBench](../runtime/public_harness/ifbench/README.md) | Following unusual instructions | 30, 100, 300 | Counted |
| [LiveCodeBench](../runtime/public_harness/livecodebench.md) | Programs for contest problems | 30, 90, 168 | Counted |
| [tau2-bench retail](../runtime/public_harness/tau2_retail/README.md) | Customer service with tools | 12, 36, 114 | Counted, in the Complete tier |
| [OpenAI MRCR](../runtime/public_harness/mrcr/README.md) | Finding an earlier answer in a long chat | 12 to 106 for each length | Extra |
| [BBEH mini](../runtime/public_harness/bbeh_mini/README.md) | Reasoning tasks | 23, 46, 115, 460 | Extra |
| [SciCode](../runtime/public_harness/scicode.md) | Scientific programming in steps | 6, 20, 59 | Extra |
| [BFCL](../runtime/public_harness/bfcl/README.md) | Function calls | 40, 120, 360 single; 40 conversations | Extra |
| [AutomationBench](../runtime/public_harness/automation_bench/README.md) | Business tasks in simulated apps | 12, 30, 102 | Extra |
| [Terminal-Bench](../runtime/public_harness/agent_tasks/README.md) | Agent tasks in a terminal | 12, 30, 89 | Extension |
| [LongBench v2](../runtime/public_harness/longbench_v2/README.md) | Questions about whole documents, at a load | 24, 88 | No |
| [SuperGPQA](../runtime/public_harness/super_gpqa/README.md) | Knowledge in 13 disciplines | 26 | Diagnostic |
| [HELMET](../runtime/public_harness/helmet/README.md) | Questions about given passages | Your own data | No |

An **extra** is asked on request and shown beside the index, never in it.

**Choosing.** To compare two files of one model, use MMLU-Pro with 350 questions or more
([how many](comparing-setups.md#how-many-questions)). To see whether a setup works at all, use a small panel. For an
assistant with tools, use tau2 retail and BFCL together.

Some of these run programs that the model wrote: read [how](sandbox.md) first.
[Adding a benchmark](contributing/adding-a-benchmark.md) says what a new one must meet.
