# vLLM as a second engine for the capability index: a proposal

Written on 28 December 2026 against `main` at `a82fcbfa`. The code is on the branch `feat/engine-vllm`, off by default.

**No real vLLM has been run by anybody at InferGrade.** This Mac cannot run the pinned build, and no NVIDIA machine was available. Whatever
is said below about how vLLM behaves comes from its documentation and its source at the tag `v0.35.0`. The tests use a stand-in server whose log lines were
written from the format strings in that source. They are constructed, not captured.

## In short

- Runner already had most of a vLLM engine. `managed_vllm.py` starts one pinned container for speed runs and for the public benchmark lane.
  It knew greedy answers only, and the index could not reach it.
- This branch adds a small engine seam to the index, puts llama.cpp behind it unchanged, and adds
  `capability-index run --engine vllm` for **the quick tier and its batches**: GPQA Diamond, MMLU-Pro, IFBench and LiveCodeBench, with thinking on
  and the makers' sampler.
- Two runs on two engines are never pooled, and `compare` gives no difference between them. The report says what the setup was.
- What is missing is a first real run, an install without Docker, and tool calls (tau2 retail), in that order.

## Where the index is tied to llama.cpp

In `capability_index.py` unless another file is named. "Seam" marks what now goes through `capability_index_engine.py`.

| What | Where | On this branch |
|---|---|---|
| Fetching the server: a pinned build by URL, size and SHA-256 | `RUNTIMES`, `runtime_pin`, `server_files`, `unpacked_server`; `runtime/llama_cpp_native_releases.json` | Seam: `fetch` |
| Naming a model: a built-in GGUF, a GGUF path, or a link with its SHA-256 | `MODELS`, `load_model`, `model_file`, `model_source` | Seam: `load_model`, `fetch`, `model_source` |
| What a run asks the lane for: binary, digest, context for one question, GPU layers | `request_for` | Seam: `model_part`, `server_part` |
| The start command: `-c`, `-np`, `-ngl`, `--jinja`, `--reasoning-format deepseek`, no prompt cache | `public_harness.server_command`, `_plain_command` | Stays. The lane already chose the server by its mode |
| Ready, and what the server confirms: `/health`, `/props`, `/apply-template`, layers from the log | `public_harness._wait_ready`, `observe_server`, `setting_problem` | Stays; `managed_vllm` has its own |
| How many at once: load once, read the cache and buffers from the log, hold them against free memory, then try one fewer | `look_at_memory`, `memory_decides`, `asks_once_first`, `default_slots`; `public_harness_escalate.memory_of`, `memory_seen`, `slots_that_fit` | Seam: `memory_decides`, `usual_at_once`, `asks_once` |
| Asking again with a larger limit, and going on after a stop | `with_escalation`, `_run_component`; `public_harness_escalate` | Seam: `continues`. vLLM can do neither |
| Sampling on the card, with `--backend-sampling` | `card_for_sampling`; `public_harness_card_sampling` | vLLM is marked as sampling by itself |
| Proof of each reply: its length, sampler and sampler chain, from the log | `public_harness._server_evidence`, `evidence_problem` | Stays; vLLM's check is in `public_harness_vllm` |
| The machine of a row, and "out of graphics memory", from the log | `machines_of`, `ran_out_of_graphics_memory` | vLLM's from its own record |
| Which runs are one setup: file SHA-256, server build, limits in order, what sampling counts as | `capability_index_batches.setup_of`, `same_run_setup`, `counts_as`, `server_of` | The engine is part of it, only where it is not llama.cpp |
| The customer model of tau2, and agent tasks | `public_harness_tau2.customer`, `agent_tasks` | Untouched. Both start a llama-server |

The older adapter layer (`adapters/base.py`, `adapters/llama_cpp.py`) is not used by the index. Its `VllmAdapter` is an attached server under
another name, and this branch leaves it alone.

## The smallest seam

An engine is one object with four facts and seven functions. The questions, prompts, reply limits, sampler settings and graders are not among them.

| It provides | llama.cpp | vLLM |
|---|---|---|
| `load_model` | a GGUF file | a Hugging Face repository at a commit |
| `refuse` | nothing | no NVIDIA card, a tier that asks again, a benchmark it cannot be asked, before any download |
| `fetch` | server archive and file | pinned image and model folder, a SHA-256 for each file |
| `model_part`, `server_part` | `managed` | `managed_vllm` |
| `usual_at_once`, `memory_decides` | the cards' free memory decides | a ceiling; vLLM decides |
| `continues`, `asks_once` | yes; where it fits | no; always |
| `setup`, `model_source` | nothing new | version, image, weight format, parser, memory share |

Starting, stopping, readiness and proof stay one level lower, in the public benchmark lane. It already had both servers behind `server.mode`, so
a second interface there would have changed the code that every llama.cpp run's identity contains, for no gain.

## vLLM today

Read on 28 December 2026.

**Version.** The newest stable release is [0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0), of 25 December 2026. Runner pins
[0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0), of 8 December, by image digest in `runtime/vllm_container.json`.
In 0.36.0 the line that logs each request's sampler and the one that logs the cache's size are the same. I did not check the other lines that Runner reads.
I left it: first a run on the version that the log readers were written for.

**Where it runs.** [Linux with Python 3.11 to 3.14](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/), and for NVIDIA cards a driver of R580 or newer.
Runner asks for 595.58.03, its own cautious limit, because the image was built with CUDA 13.2. **Check that on the 4090 machine first.**

**Apple Silicon has a path.** [vLLM-Metal](https://github.com/vllm-project/vllm-metal) is a community plugin of the vLLM project that computes with MLX. Its
[0.35.0](https://github.com/vllm-project/vllm-metal/releases/tag/v0.35.0) is of 12 December 2026, with ready wheels for macOS 15 or newer. The main project's
own [macOS support](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/) uses the processor, is called experimental and has to be compiled.
vLLM-Metal would be a third engine for us, with other kernels and other model files. It is not covered here, and nothing was installed.

**Installing and pinning.** Three ways: the [Docker image](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) by digest (10 GB, what Runner has), a wheel from PyPI
into a Python environment of its own ([0.36.0](https://pypi.org/project/vllm/0.36.0/) asks for exactly `torch==2.14.0`), or source. The wheel is the way without Docker.

**Models and quantization.** A model is a repository at a commit: weights as safetensors, tokenizer, chat template and settings.
vLLM's [table](https://docs.vllm.ai/en/stable/features/quantization/) lists AWQ, GPTQ, FP8, INT8 and bitsandbytes as working on the 4090's generation. Runner takes bfloat16, float16, AWQ,
GPTQ, FP8 and compressed-tensors, and reads which it is from the model's own `config.json`. It refuses 4-bit floating-point formats, because NVIDIA reports wrong results for one of
them in this CUDA version. bitsandbytes is not offered, because nobody here has pinned it.
[GGUF](https://docs.vllm.ai/en/stable/features/quantization/gguf/) needs a separate plugin, and vLLM calls it "highly experimental and under-optimized". So the two engines cannot in practice be
given the same file.

**Identity without a single file.** `setup.model.sha256` is one digest over the name and SHA-256 of every file. A changed chat template is therefore another
model, which is right: it changes the prompt. Repository, commit and weight format stand beside it.

**How many at once.** There are no slots. A context is not reserved: the cache is cut into small blocks, new requests join the running batch at every step, and
`--max-num-seqs` is only a ceiling. If the cache fills, vLLM [preempts](https://docs.vllm.ai/en/stable/configuration/optimization/) a request and computes it again later. So llama.cpp's cost for
slots that are not neighbours does not exist, nor does the memory estimate. What replaces "number at once" is three things: the ceiling that Runner sends (16 in every tier), how many full
contexts vLLM says fit, and how often a request had to give way. All three are in the report.

**Context and reply limits.** `--max-model-len` is the most for one request, prompt and reply. If a prompt leaves less room than `max_tokens`, vLLM shortens the limit without telling the
client. Runner reads the logged limit and gives such a run no score.

**Sampler.** The harness already sends `repetition_penalty`, which is vLLM's name for `repeat_penalty`. `top_k` 0 means off in both. `mirostat`, DRY, XTC and the sampler order do not exist, and are off or neutral in our
requests. By default vLLM fills gaps from the model's `generation_config.json`; Runner switches that off, so only the settings from the card apply. vLLM logs every sampler setting of every request, and the run needs
all of them to be right.

**Thinking.** vLLM separates thinking only with a [parser named for the model](https://docs.vllm.ai/en/stable/features/reasoning_outputs/) and returns it in `reasoning`, no longer in `reasoning_content`. Both pinned
harnesses read either name (checked in the source of EvalScope 1.16.0 and Inspect 0.3.298). Without a parser the thinking may be graded as answer. That is a mark in the report, not a refusal.

**Tool calls** need `--enable-auto-tool-choice` and a [parser for the model](https://docs.vllm.ai/en/stable/features/tool_calling/). llama-server constrains calls with a grammar; vLLM by default only reads them out of the text,
so a small model can fail here where it does not there. That is why tau2 retail is a step of its own.

**Memory and speed.** The start-up log gives the size of the weights and of the cache, and `/metrics` gives [counters](https://docs.vllm.ai/en/stable/usage/metrics/) for tokens and preemptions and histograms for the time to the first token. When memory
runs out while loading, the server ends with one of a few sentences, which Runner turns into names such as `context_does_not_fit`. When it runs out later, the engine can die while the web server still answers,
so Runner asks `/health` too.

**The same reply twice.** vLLM [does not promise it](https://docs.vllm.ai/en/stable/usage/reproducibility/) with several requests at once, even with a seed. Nor does llama-server.

## What must not be assumed equal

- **Sampler.** With the settings alike, the order is not. vLLM applies penalties, temperature, min-p, then top-k and top-p. Runner has llama-server apply the temperature last. At a temperature of 1 that is the
  same. At 0.6 with a top-p of 0.95, vLLM keeps fewer tokens to draw from. A repetition penalty looks at the whole prompt and reply in vLLM, and at the last 64 tokens in llama-server.
- **Weights.** Q4_K_M, AWQ, GPTQ and FP8 are four different roundings. Only bfloat16 on both sides is the same numbers.
- **Prompt.** The template is rendered by Python's Jinja in one and by llama.cpp's own code in the other, and the tokenizers are two programs. The number of prompt tokens per question shows a difference, and a real run should check it first.

So results are labelled with the engine and matched like this:

| Two runs | Pool | Compare |
|---|---|---|
| Both on vLLM, same files, same image, same limits | Yes | Yes |
| Both on vLLM, other model or format | No | Yes, as two models |
| One on each engine, whatever the model | No | Listed side by side, each benchmark left out of the differences with the reason |

Whether the engine moves a score is a question for the report on setup effects, not for the capability number.

## What is built, and what is only planned

Built: the seam; `--engine vllm` and `--reasoning-parser`; the makers' sampler and thinking on in the lane's vLLM path, checked against the log at the start, at the end and in the regrade; the
origin of LiveCodeBench's replies; report, page, `pool`, `compare` and `--batch next` that know the engine; and `deliver` refusing such a run until the Hub does.

Planned, in this order:

1. **A first real run,** then real logs in place of the constructed ones in `tests/fixtures/vllm`.
2. **Without Docker.** Build an environment from a lock file with hashes, as the harnesses' own environments are built, and start `vllm serve` as a child process on loopback. `managed_vllm.serve_options`,
   `observe` and the log readers stay. `container`, `placement` and the image check get a second form. The lock can only be made and tried on Linux.
3. **Standard and full tiers.** They ask again what ran out. Either each limit gets a container of its own, which the escalation module's folders already fit, or those tiers ask once with the last limit on vLLM, which is
   another measurement. I would do the first.
4. **tau2 retail:** a tool parser named per model, one benchmark that proves it, and room for the customer beside the container.
5. **Speed.** `endpoint-performance` already times this container. No new code before there is a card.

## The first real run

On the 4090 machine. Both models are current and native to vLLM 0.35.0: LFM3 1.7B (23 October 2026, 3.5 GB, one card) to prove the plumbing, and MiniCPM5 15B-A2.5B
(18 November 2026, 30 GB, both cards) for the comparison. **Spark-X2.6-4B, our usual small model, is in the list of supported models of neither 0.35.0 nor 0.36.0** and will be refused.

```bash
# 1. The driver has to be 595.58.03 or newer, and Docker has to list the runtime "nvidia".
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv && docker info --format '{{.ServerVersion}} {{json .Runtimes}}'

# 2. The branch.
mkdir -p ~/infergrade-4090 && cd ~/infergrade-4090 && git clone --branch feat/engine-vllm https://github.com/bfogels/infergrade-runner.git runner-vllm

# 3. One benchmark, 30 questions. Fetches the image (10 GB), the model (3.5 GB) and the benchmark tools (1.2 GB).
python3 runner-vllm/scripts/capability_index.py run --engine vllm --model LiquidAI/LFM3-1.7B@f72dfe953f534820b0cbbbff63b003fd2d43ced5 \
  --sampler temperature=0.1,top_k=50,repeat_penalty=1.1 --sampler-source https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/README.md \
  --tier quick --components ifbench --output index-runs/lfm3-vllm-first
```

If step 3 is refused with `setting_not_as_requested` or gets no score although every question was answered, the constructed log lines were wrong. That is the likeliest failure. Keep
`index-runs/lfm3-vllm-first/runs/ifbench/private/server.log`: it replaces the fixtures. At this log
level vLLM should write no questions into it, but nobody has seen a real one, so look through it before it goes anywhere.

Then the comparison, at the same precision on the same cards. The makers publish a bfloat16 GGUF, so the weights are the same numbers.

```bash
SOURCE=https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/README.md
python3 runner-vllm/scripts/capability_index.py run --engine vllm --model openbmb/MiniCPM5-15B-A2.5B@060a32668a2363f99451509bac436c103e7c5268 \
  --reasoning-parser qwen3 --sampler temperature=1.0,top_p=0.95,min_p=0.0 --sampler-source $SOURCE --cards 0,1 --tier quick --output index-runs/minicpm5-vllm

curl -L -o MiniCPM5-15B-A2.5B-BF16.gguf https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-BF16.gguf
echo "46fafffe4cfa5349e07837399509bcf513628f97df231a13f6815ed9ffceb018  MiniCPM5-15B-A2.5B-BF16.gguf" | sha256sum -c
for seed in 1 2; do python3 runner-vllm/scripts/capability_index.py run --model MiniCPM5-15B-A2.5B-BF16.gguf \
  --sampler temperature=1.0,top_p=0.95,min_p=0.0 --sampler-source $SOURCE --cards 0,1 --tier quick --seed $seed --output index-runs/minicpm5-llama-$seed; done
```

`qwen3` is the parser that MiniCPM5's own card names for vLLM. Its temperature is 1, so the order of the samplers makes no difference here.
The two llama.cpp runs give the yardstick: one setup asked twice changed 14 to 23% of its grades in our earlier runs.

```bash
cat > flips.py <<'EOF'
import json, pathlib, sys
one, two = (pathlib.Path(name) / "runs" for name in sys.argv[1:3])
for report in sorted(one.glob("*/report.json")):
    other = two / report.parent.name / "report.json"
    if other.is_file():
        a, b = ({item["item_id"]: item["scores"] for item in json.loads(path.read_text())["items"] if item.get("scores")} for path in (report, other))
        metric = next(iter(next(iter(a.values()))))
        both = [(a[name][metric], b[name][metric]) for name in a if name in b]
        print("%-16s %d questions, %d right and %d right, %d grades differ" % (report.parent.name, len(both), sum(x for x, _ in both), sum(y for _, y in both), sum(x != y for x, y in both)))
EOF
python3 flips.py index-runs/minicpm5-llama-1 index-runs/minicpm5-llama-2
python3 flips.py index-runs/minicpm5-llama-1 index-runs/minicpm5-vllm
```

**It passes if** all of these hold:

1. Every benchmark on vLLM ends "ok, verified". So the log accounted for every reply, token and sampler setting, and the regrade gave the same grades.
2. No answer holds thinking text, and `thinking` is observed. Otherwise the parser is wrong.
3. The prompts have the same number of tokens on both engines (`input_tokens` of each item in `report.json`), or the difference is understood.
4. No more grades differ between vLLM and llama.cpp than between the two llama.cpp seeds by more than a few questions, and the difference has no steady direction over the four benchmarks.
5. Both log what they did to memory: full contexts that fit, preemptions.

30 to 50 questions for each benchmark can show a broken engine. They cannot show that two engines are equal. For that, ask more batches.

## Decisions that are yours

1. **Command line first, or the desktop app too?** I recommend the command line only, until a real run passes and there is an install without Docker. The app is a poor place to ask for a 10 GB image and a driver version.
2. **Docker or a private Python environment?** I recommend proving the engine on the container, which exists and shuts the server in well, then building the environment and making it the default. The container stays for those who have Docker.
3. **Move the pin to 0.36.0?** After the first run on 0.35.0. Then move it on a schedule, because new models need new versions: about every second release.
4. **Which weights on vLLM by default?** I recommend what the makers publish: bfloat16 where it fits, otherwise their own FP8 or INT4 in compressed-tensors. No third-party quantizations as defaults.
5. **Does an index from vLLM stand in the same list as one from llama.cpp?** I recommend yes, with the engine on the row and no ranking across engines, until the comparison above has been made for three or four models.
6. **A Mac on vLLM-Metal?** Not now. llama.cpp serves Macs, and it would be a third set of kernels to check.
7. **Rent a card before the 4090 machine is reachable?** Not needed. Nothing was rented.
