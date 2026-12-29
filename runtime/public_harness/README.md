# The public benchmark lane

Runs a pinned, unmodified public benchmark tool against one local model server, then grades the saved replies again offline.
The tool writes every prompt and grades every reply. Runner starts the server, picks the pinned questions, reads the tool's
logs and counts. **It holds no prompt, answer parser or scorer of its own.**

Experimental. A run that you start yourself is not uploaded; a [Hub job](../../docs/hub-jobs.md#experimental-jobs) sends its
report. Results are no result bundles and feed no Hub score. [Benchmarks](../../docs/benchmarks.md)
lists what can be asked, and each benchmark has a README in its folder here.

```bash
infergrade public-benchmark prepare                                                    # tools and their data
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark run --request-file request.json --output runs/one --resume
infergrade public-benchmark rescore --output runs/one
```

`prepare` is the only step that uses the network. It installs the tools (about 1.2 GB, Python 3.11 to 3.13) under
`~/.cache/infergrade/harness` or `INFERGRADE_HARNESS_CACHE_DIR`. `--panel <panel>` also fetches the data of one panel. macOS
and Linux only.

## The request

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "ifbench-30-v1",
  "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99},
  "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 61440,
             "wall_seconds": 3600, "request_timeout_seconds": 600}
}
```

**A server that you already run:** `"model": {"label": "..."}` and
`"server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "..."}`. This machine only. Less can be
checked then, so the result is labelled `community_observation`.

| `protocol` | Thinking | Sampler | Use it to |
|---|---|---|---|
| `paired_v1` | Asked to be off | Greedy | Compare setups of one model |
| `reference_v1` | Asked to be on | Quoted from the model card | Run a model as its makers recommend |
| `default_v1` | No switch is sent; the engine decides | Quoted from the model card | See what a plain chat request gets |

The last two need the sampler, and take a `seed` (1 if left out):

```json
"sampler": {"settings": {"temperature": 0.6, "top_p": 0.95},
            "source": "https://huggingface.co/<org>/<model>/blob/<commit>/README.md"},
"seed": 2
```

Settings that the card does not name are switched off and not left to the server.

**Optional fields.** Unknown fields are refused.

| Field | Means |
|---|---|
| `concurrency` | Questions asked at once, 1 to 16, on panels of single questions. The server gets as many slots with the full context each. Replies are then not reproducible from the seed |
| `escalation` | [Ask again with more room](#escalating-reply-limits) what ran out |
| `server.kv_cache` | [Precision of the KV cache](../../docs/speed-and-capacity.md#kv-cache-precision) |
| `server.sampling_on_card` | `true` samples on the graphics card where the server can. Faster with many questions at once |
| `model_code` | `"runs_in_a_sandbox"`, required for LiveCodeBench and refused elsewhere |
| `customer`, `prompt_cache` | For [tau2](tau2_retail/README.md) and [LongBench v2](longbench_v2/README.md) only |

| Exit | Meaning |
|---|---|
| 0 | The run has a score, or the regrade matched |
| 2 | Refused or failed |
| 3 | No score yet. `--resume` continues |
| 4 | The regrade did not match |

## What is checked

A run gets a score only if all of this holds:

- **The questions** are the pinned ones, sent as the unmodified tool sends them, and each grade is for the saved reply.
- **The tool** is the pinned release, compared file by file on every run.
- **The server** confirms its context, chat template and GPU layers, and stays the same for the whole run. Its log shows a
  generation for every reply, with the sampler that was asked for. An attached server cannot prove the last two.
- **The replies** are real ones and within the limits. `request_timeout_seconds` is how long the server may be silent, and
  only `wall_seconds` limits the run.
- **The machine** is calm: no other benchmark or model server that Runner can see, and normal memory pressure on a Mac.

`rescore` reads everything from the saved logs again and has the tool grade again. It proves the grading of the saved text,
not where the text came from. Someone who changes every file to fit is not found out.

### Items without a grade

A tool can fail to grade a question. Up to one in twenty (one on a panel under 20) count as not right, and the report
counts them and gives the score if all had been right. With more there is no score, which is not a score of 0. SciCode needs
every grade, and so does a comparison.

## Escalating reply limits

```json
"limits": {"output_tokens_per_item": 8192, "total_output_tokens": 6000000, "wall_seconds": 86400, "request_timeout_seconds": 3600},
"escalation": {"ceiling_tokens": 32768, "factor": 2}
```

Every question is asked with the first limit. Only replies that ran out are asked again, with the next limit, up to the
ceiling (at most 65,536). `"limits": [8192, 32768]` in `escalation` names the steps in place of the factor. The report shows
the score at each limit.

- `context_tokens` is for the first limit. Later limits get more.
- With one question at a time, a reply that ran out is continued (`re_asks: continued`). With several at once it is drawn
  anew (`asked_again`).
- Benchmarks whose items hold many replies keep the first limit: tau2, AutomationBench, BFCL multi-turn and SciCode. So do
  SuperGPQA and LongBench v2.
- `public-benchmark compare` refuses an escalated run. `capability-index compare` reads them.

## Compare

`public-benchmark compare` pairs two finished runs question by question. See
[comparing setups](../../docs/comparing-setups.md#two-finished-runs). `check-curve --longer A --shorter B` checks whether a
run with a smaller reply limit gives what the longer run suggests.

## vLLM

**Built and tested with stand-ins only. No NVIDIA card has run it yet.** Take `model` and `server` from a
[vLLM speed run](../../docs/speed-and-capacity.md#vllm). Such a run takes `paired_v1` only, cannot be resumed, and refuses
SciCode, BFCL, tau2, LiveCodeBench and AutomationBench. Two vLLM runs compare if only the model folder and its format
differ. A vLLM run never compares with a llama.cpp run.

## The output

| File | Holds |
|---|---|
| `report.json` | Settings, scores with intervals, lengths, times, and one outcome for each item, without question or reply text |
| `rescore.json` | The regrade |
| `run.json` | What `--resume` checks |
| `private/` | Questions, replies and logs. Keep it off the web |

Read these before the score:

- `hit_token_cap`: replies that were cut off. They mostly count as wrong.
- `caveats`: what is to be said beside a score that stands.
- `thinking.verdict`: what the replies showed about thinking. A switch that was sent is no proof that the model obeyed.
- `observed`: seconds and tokens for each question. Indicative only. Measure speed with
  [`endpoint-performance`](../../docs/speed-and-capacity.md#a-server-under-load).

## Limits

- `default_v1` has only run against a stand-in server.
- llama-server does not log the seed, so a run cannot prove that it took effect.
- A server build that logs in another way gets no score until Runner knows its format.
- Split GGUF files are refused.
- A question can be sent several times when a request fails: up to 15 with EvalScope and 9 with Inspect.

## What is in this folder

`harnesses.json` pins the tools, `*.lock.txt` their packages, `panels/` the questions by id and digest, and `workloads/` the
loads of the speed lane. A changed prompt, scorer, dataset or option needs a higher number for that benchmark in
`python/runner-core/src/infergrade/public_harness_scoring.py`. When unsure, raise it.
