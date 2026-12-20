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

# Once per machine: the build in use against itself. Is this machine steady enough?
infergrade engine-qualification baseline --platform metal \
  --in-use builds/b13368/llama-b13368/llama-server \
  --model lfm3-1.7b=/models/LFM3-1.7B-Q4_K_M.gguf --output runs/baseline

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
A baseline ends with 0 (`baseline_steady`) or 5, and never counts for any build.
Unset `LD_LIBRARY_PATH` first: with it, both builds could load the same other libraries, so
`run` refuses.

**Start with the baseline.** It takes as long as one family. If it is not steady, no build can
qualify on that machine with that model, and the record shows which check is the reason, such as
too much spread in speed or answers that the build does not repeat.

**A person can still accept a build that ends "not proven".** That outcome means this command
could not show that nothing got worse. It is not a finding against the build. Read the reasons
and the figures in the record, look at what differs, and write the decision down in the pull
request that moves the pin. The record itself stays "not proven".

## What is checked

The build in use runs first, then the new one, then the build in use again. Anything the
build in use cannot do itself proves nothing about the new one, and anything it does that the
new one does not keeps the new one from qualifying.

| Check | Rejected if the new build | Not proven if |
|---|---|---|
| `load` | fails to load the model, or dies while answering, twice | it worked only the second time, both builds report the same name or none, or the build in use cannot open the model |
| `device` | keeps weights, layers, cache or compute memory on the CPU that the build in use keeps on the GPU | the log does not show it, the GPUs differ, a kind of memory on the CPU grew by over 16 MiB and 5%, or a build uses another kind of device. A Metal run never counts as CUDA, nor a GPU build as CPU |
| `settings` | | the log does not confirm context, template or plain greedy sampling |
| `memory` | reserves over 5% more for the same settings, in all or on the GPU | it leaves out a kind of memory that the build in use reports, or reports a new one |
| `template` | drops a message, an earlier tool call, a tool or a parameter from the prompt | it writes a prompt differently |
| `tools` | breaks a call that works in the build in use: an error, broken arguments, a call left in the text, or none when one was required | its replies come back differently in any way, unless it repairs a broken call, or the build in use makes no usable call at all |
| `thinking` | loses the on/off switch, mixes thinking into the answer, or thinks more often when it is off | thinking replies differ by more than noise in their first 256 tokens, it does not finish one that the build in use finishes, or neither question was thought about and then answered by both |
| `answers` | fails on a question, or loses on the graded panel | they differ by more than noise and no graded panel settles it |
| `speed` | is more than 5% slower, beyond doubt | 5% slower is not ruled out, it fails a timed request that the build in use answers, its streamed replies are not the ones it gives without streaming, or follow-ups reuse less of the conversation |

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

Pairs of runs in alternating order (old-new, new-old, ...), each build started fresh. Each turn
times two workloads of [`endpoint-performance`](endpoint_performance.md), one request at a time:
15 short prompts with 128 tokens each, and two conversations about long documents. For every
prompt the new build's time is divided by the old one's, and the middle value counts for the
pair. Three things are judged apart: writing, the first token of a short prompt, and reading
a long prompt (about 2,700 new tokens).

**Two looks.** Speed is judged after six pairs. If that leaves it open and nothing else is, six
more follow in the same run, and all twelve are judged. Never more. Both looks use the stricter
97.5% bound on each side, so looking twice keeps the risk for each measure at 5% at most. The
whole interval must be below 5% slower to pass, and above to reject.

| Spread between pairs | A good build passes after six pairs | After up to twelve | A build exactly 5% slower at one thing passes | Twelve pairs reject, 4 times in 5, from a real slowdown of |
|---|---|---|---|---|
| 2% | 99% | 100% | 4% | 6.9% |
| 3% | 69% | 100% | 4% | 7.8% |
| 4% | 30% | 92% | 3% | 8.8% |
| 5% | 12% | 66% | 2% | 9.8% |
| 8% | 1% | 12% | 1% | 12.7% |

"Passes" means all three measures, simulated as varying independently with the same spread. If
they move together, a good build passes more often. Every record states its own spreads, the
slowdown it would have rejected, and how many questions were left out. On a machine with a
spread of 8% hardly any build can qualify, which the baseline shows beforehand.

**What is streamed is checked too,** because people read streams. A short reply that was streamed
must be the one the same build gave without streaming, with the same length and ending. If the
stream stops at the 128-token limit, its text must equal the text of the first 128 tokens of
that answer, token by token. An answer with thinking cannot be cut that way, so it is left out. So a
harmless different word does not count here, and a stream that is cut, garbled or mixed with
thinking does. Replies to long prompts carry a random mark, so there only the kind of thinking
and, over all pairs, earlier endings are compared. Follow-up questions are not part of the 5%
rule. They count if the new build reuses less of the conversation, or takes over 1.5 times as long.

**The middle value of 15 questions hides a slowdown in fewer than half of them,** and long rows
give their first token only. So two coarse checks stand beside the 5% rule. Summed over all
short questions, writing and first tokens must not take over 10% longer. Writing after a long
prompt must not either. Both use the average over the pairs and no interval, so they catch large
changes only; 7 of 15 questions taking twice as long is one.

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
10% of the time in two runs and 23% in five. So a new run never undoes an earlier one, and a
run that was started and given up counts against the build until it is finished. To finish a
run, also to add `--graded`, use `--resume` in the same folder.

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
35 for `gemma-4-e4b` and `minicpm5-15b-a2.5b`, and 70 for `ornith-1.5-9b`. Six more
pairs add 15 to 45 minutes. The machine has to stay quiet. `--graded` adds one to six hours per
family, only if it is needed.

## Limits

- No real build has been through this yet. Every fault above was tried with stand-in builds.
- A model that only the new build opens cannot qualify, because there is nothing to compare
  with. The record says that the new build opens it.
- **Loading time is not judged.** One user at a time, up to 8,192 tokens of context, text only.
- Only the first 256 tokens of a thinking reply are compared, and whether it ends with an answer.
  Later on, a harmless rounding change leads to other words too easily.
- Two packages of the same release report the same name, so they end as "not proven".
- Memory is what the server reports reserving at load, not a measured peak.
- Device use is the server's own report. A build that claims the GPU and computes on the CPU
  would show up as slower.
- Memory pressure is watched on macOS only. On Linux, keep the machine free yourself.
- A build whose libraries are not beside `llama-server`, as with Homebrew, is refused.
- Records are plain files on this machine and are not signed.
