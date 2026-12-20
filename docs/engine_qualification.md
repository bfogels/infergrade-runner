# Engine qualification (experimental)

May a new llama.cpp build be offered in place of the one in use? This command runs both
builds on one machine with one pinned model file per architecture and answers, per platform
and model family: **qualified**, **rejected** with the reason, or **not proven**. Not proven
is never treated as qualified.

It writes a record. It installs, selects, pins and publishes nothing. When an update is due,
and how to make it, is in [Keeping llama.cpp current](llama_cpp_update_procedure.md).

```bash
infergrade public-benchmark prepare     # once; the only step that uses the network

# Fetch and check both builds. Nothing is installed or run.
for tag in b13368 b13526; do
  gh api repos/ggml-org/llama.cpp/releases/tags/$tag > $tag.json
  python3 scripts/verify_llama_cpp_release_asset.py --release-json $tag.json \
    --platform macos-arm64 --output $tag-receipt.json --retain-runtime-dir builds/$tag
done

infergrade engine-qualification run --platform metal \
  --in-use builds/b13368/llama-b13368/llama-server \
  --candidate builds/b13526/llama-b13526/llama-server \
  --model lfm3-1.7b=/models/LFM3-1.7B-Q4_K_M.gguf \
  --model spark-x2.6-4b=/models/Spark-X2.6-4B-Q4_K_M.gguf \
  --output runs/b13526

infergrade engine-qualification show --platform metal --records runs \
  --in-use builds/b13368/llama-b13368/llama-server \
  --candidate builds/b13526/llama-b13526/llama-server
```

Without `--in-use` it takes the managed runtime that is selected, the one
`infergrade-runner runtime status` shows. That can be older than the release Runner installs
by default, so the result says whether it was that release (`in_use_is_the_pinned_release`).

| Exit | Meaning |
|---|---|
| 0 | Every family qualified |
| 2 | Refused, or a family could not be tested, for example because its file is missing |
| 3 | Stopped, or the machine was busy. `--resume` continues and repeats no finished step |
| 4 | At least one family was rejected |
| 5 | None rejected, at least one not proven |

`show` uses the same codes for the families it lists; `--family` picks some of them.
Unset `LD_LIBRARY_PATH` first: with it, both builds could load the same other libraries, so
`run` refuses.

## What is checked

The build in use runs first, then the new one, then the build in use again. Anything the
build in use cannot do itself proves nothing about the new one, and anything it does that the
new one does not keeps the new one from qualifying.

| Check | Rejected if the new build | Not proven if |
|---|---|---|
| `load` | fails to load the model, or dies while answering, twice | it worked only the second time, both builds report the same name or none, or the build in use cannot open the model |
| `device` | keeps weights, layers, cache or compute memory on the CPU that the build in use keeps on the GPU | the log does not show it, the GPUs differ, or a build uses another kind of device. A Metal run never counts as CUDA, nor a GPU build as CPU |
| `settings` | | the log does not confirm context, template or plain greedy sampling |
| `memory` | reserves over 5% more for the same settings, in all or on the GPU | it leaves out a kind of memory that the build in use reports |
| `template` | drops a message, an earlier tool call, a tool or a parameter from the prompt | it writes a prompt differently |
| `tools` | breaks a call that works in the build in use: an error, broken arguments, a call left in the text, or none when one was required | its calls come back differently in any way, or the build in use makes no usable call either |
| `thinking` | loses the on/off switch, mixes thinking into the answer, or thinks more often when it is off | answers with thinking on differ by more than noise, or no question was thought about and then answered by both |
| `answers` | fails on a question, or loses on the graded panel | they differ by more than noise and no graded panel settles it |
| `speed` | is more than 5% slower, beyond doubt | 5% slower is not ruled out, or it fails a timed request that the build in use answers |

A request that fails is tried once more. If it then works, the build is not rejected, but it
is not qualified either, unless the build in use needed the second try as well.

All requests go through the server's own `/apply-template` and `/v1/chat/completions`. The
text of the tool, thinking and template requests is from llama.cpp's server tests; two of the
conversations are put together from several of them. The 34 answer questions are the 30
prompts of `ifbench-30-v1` and four long MTRAG conversations with earlier turns.

## When is a different answer a fault?

Greedy answers can change for good reasons. A faster kernel rounds differently, two words are
almost tied, and the rest of the reply follows the other word. So equal text is not the rule.
The server also returns the probability of every token, which shows why two replies part.

**Noise** needs all of this:

- At the first different token, each build gives the other's token at least half the
  probability of its own.
- Over the tokens before that, the log-probabilities moved by 0.01 or less on average, **for
  every question by itself**.
- At least half of the old build's tokens could be compared, for the short and for the long
  questions separately. Nothing can be compared after two replies part.
- Equal tokens come back as equal text.
- The build in use meets the same rules against itself. That is the noise floor.

**More than noise** means the engine computes something else. That can be a fix as well as a
fault, so it rejects nothing. With `--graded`, both builds get 350 MMLU-Pro questions through
[`public-benchmark`](public_harness_lane.md), compared question by question:

- It settles differences in the **short answers** and in the plain prompt only, because it sends
  one short message without tools, history or thinking. Differences in long conversations,
  tool calls, thinking or other prompts stay "not proven" until someone looks at them.
- It passes if a loss of 5 points is ruled out, no smaller loss is certain, and the build in
  use scores clearly above guessing. The record keeps a note of what it cleared. A loss
  beyond 5 points rejects.
- The record keeps the official grades and both bounds from counting cut-off answers
  as lost and as won. A budget-specific result cannot qualify a build. A measured loss
  beyond the margin still rejects at the tested limit.
- It rules out a 5-point loss in about 4 of 5 cases if up to 11% of the grades change and the
  builds are equally good.
- It runs only if nothing else is open, because it takes hours.

Between b11429 and b13368, [599 of 600 replies](https://github.com/bfogels/infergrade-runner/pull/808)
from two models were word for word the same on an M1 Pro, so most updates should pass as noise.
**The limits are reasoned, not calibrated on real builds.** Every record and every output says
so. Look at `worst_mean_drift` in the first real records before relying on them.

## Speed

Six pairs, each build started fresh, in alternating order (old-new, new-old, ...). Each turn
times two workloads of [`endpoint-performance`](endpoint_performance.md), one request at a time:
15 short prompts with 128 tokens each, and two conversations about long documents. For every
prompt the new build's time is divided by the old one's, and the middle value counts for the
pair. Three things are judged apart: writing, the first token of a short prompt, and reading
a long prompt (about 2,700 new tokens).

The spread between the six pairs gives a 90% interval. All of it must be below 5% slower to
pass, and all of it above to reject. What six pairs can tell depends on that spread:

| Spread between pairs | An equally fast build passes one measure | All three | One measure rejects, 4 times in 5, from a real slowdown of |
|---|---|---|---|
| 1% | 100% | 100% | 6.3% |
| 2% | 100% | 100% | 7.5% |
| 3% | 96% | 88% | 8.8% |
| 5% | 66% | 29% | 11.4% |

"All three" assumes that they vary independently and equally. If they move together it is
higher. A build that is exactly 5% slower passes at most 1 time in 20. Every record states its
own spreads, the slowdown it would have rejected, and how many questions were left out.

A pair that is interrupted or disturbed by memory pressure is thrown away whole and measured
again, and so is one in which the build in use failed; the record counts these. If the new
build fails, that stays.

## Records

`<output>/<platform>-<family>/record.json` holds the outcome, the reasons, the numbers behind
each check and the SHA-256 digests of both servers, the libraries beside them and the model
file. It holds no question, reply or path. Those stay in `private/` next to it.

`show` uses a record only for exactly those files, that platform and the rules it was made
under. A rebuilt library, another quant or a changed rule makes it "not proven" again. So does
a record whose outcome does not follow from its own checks. Records it sets aside are counted.

**Every run counts.** A family is qualified only if all its valid records say so, and `show`
lists each one against it. If one pass were enough, a build exactly 5% slower would get through
10% of the time in two runs and 23% in five. So a new run never undoes an earlier one. To
finish a run, for example with `--graded`, use `--resume` in the same folder.

## Sentinel models

`runtime/engine_qualification.json` lists them with the reason for each, the exact revision
and digest. Facts are from the Hugging Face API on 19 December 2026.

| Family | Architecture | File | Needs |
|---|---|---|---|
| `spark-x2.6-4b` | `spark2_5` | 2.6 GB | 16 GB |
| `minicpm5-2b` | `llama` | 1.6 GB | 16 GB |
| `lfm3-1.7b` | `lfm3` | 1.1 GB | 16 GB |
| `ornith-1.5-9b` | `qwen35` | 5.8 GB | 16 GB |
| `gemma-4-e4b` | `gemma4` | 5.2 GB | 16 GB |
| `minicpm5-15b-a2.5b` | `minicpm5_moe` | 9.1 GB | 16 GB |
| `ornith-1.5-35b-a3b` | `qwen35moe` | 21.7 GB | 48 GB of GPU memory |
| `qwen4-35b-a3b` | `qwen4exp` | 35.2 GB | 48 GB of GPU memory |

## How long it takes

Estimates for an M1 Pro with 16 GB from earlier speeds on that machine, not measured with
this command: about 20 minutes for `lfm3-1.7b`, 30 for `minicpm5-2b`, 40 for `spark-x2.6-4b`,
35 for `gemma-4-e4b` and `minicpm5-15b-a2.5b`, and 70 for `ornith-1.5-9b`. The machine has
to stay quiet. `--graded` adds one to six hours per family, only if it is needed.

## Limits

- No real build has been through this yet. Every fault above was tried with stand-in builds.
- A model that only the new build opens cannot qualify, because there is nothing to compare
  with. The record says that the new build opens it.
- **Loading time is not judged.** One user at a time, up to 8,192 tokens of context, text only.
- Two packages of the same release report the same name, so they end as "not proven".
- Memory is what the server reports reserving at load, not a measured peak.
- Device use is the server's own report. A build that claims the GPU and computes on the CPU
  would show up as slower.
- Memory pressure is watched on macOS only. On Linux, keep the machine free yourself.
- A build whose libraries are not beside `llama-server`, as with Homebrew, is refused.
- Records are plain files on this machine and are not signed.
