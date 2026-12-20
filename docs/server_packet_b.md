# Server packet B: metered reference (experimental)

One command that measures what real capability tests cost on a Linux machine with two
24 GB NVIDIA GPUs: time, tokens, GPU-hours and cut-off replies, for a small and a strong
model. From that it forecasts larger runs. It needs no Hub, pairing or account, and
publishes nothing.

**Run [packet A](server_packet_a.md) first, and this only after A has passed.**

**Needs, besides what packet A needs:**
- 80 GB of free disk, and 30 GB where Docker keeps its images
- 8 GB free on the first GPU and 18 GB free on both
- Docker with Compose, usable by your account without `sudo`, with 4 CPUs and 8 GB of
  memory or more. Without Docker, add `--skip agent`.

The agent tasks run commands that a model wrote. They run inside containers, with no home
folder, credentials or Docker socket, but with Internet access. Docker is the only wall, so
use a machine that holds nothing sensitive. [Details](agent_tasks.md#isolation).

```bash
git clone https://github.com/bfogels/infergrade-runner.git
```

```bash
git -C infergrade-runner checkout <commit named in the handoff>
```

Show every step and its limits. This starts nothing:

```bash
python3 infergrade-runner/scripts/server_packet_b.py limits
```

Start it in the evening. `tmux` keeps it running when your connection ends:

```bash
tmux new -s packet-b
```

```bash
python3 infergrade-runner/scripts/server_packet_b.py run --output packet-b
```

It ends with the one file to send back: `packet-b/packet-b.tar.gz`.

**It stops after 10 hours,** downloads included. I expect 6 to 10 hours, which is an
estimate and not a measurement. If it stops earlier, or time runs out, run the same command
again. Finished steps are kept, and the one that broke off continues where it stopped. An
agent task that was interrupted starts over.

| You want | Add |
|---|---|
| Leave something out | `--skip agent`, `--skip strong`, `--skip bbeh small-agent-native`, ... |
| More or less time in all | `--hours 14` (1 to 24) |

**`--hours` is the total for the folder,** and what earlier runs used counts. After 9 hours,
`--hours 14` allows 5 more, and `--hours 4` allows nothing more. Left out, the folder keeps the
total it had. If no step fits into what is left, nothing is started, and the archive keeps
what was measured.

A step that failed stays on record as failed, also if you leave it out later.

## What it does

| Order | Steps | What is asked | Longest reply | Limit per step |
|---|---|---|---|---|
| 1 | `small-…-standard`, then `strong-…-standard` | IFBench 30, MMLU-Pro 28, BBEH mini 46. Thinking off, greedy | 8,192 tokens | 20, 20 and 60 minutes |
| 2 | `small-…-native`, then `strong-…-native` | The same questions with thinking on and the sampler its makers recommend | 32,768 tokens | 60, 60 and 120 minutes |
| 3 | `small-scicode-native`, `strong-scicode-native` | Six SciCode problems. **Skipped: not part of this packet yet** | | |
| 4 | `strong-agent-native`, `small-agent-native` | 12 Terminal-Bench 2.1 tasks with Harbor and Terminus 2, as in [agent tasks](agent_tasks.md) | 16,384 tokens, 100 turns per task | 5 hours |

Every step also has 15 minutes for checking files and grading again. Before that it downloads 41 GB
(at most 2 hours). With every retry and new start at most 61 GB are received for these files.
Not counted there are the benchmark tools (about 1.5 GB) and the task images (about 2 GB for
each agent step, removed afterwards). `limits` also lists requests, tokens and GPU-hours for each step. Agent tasks
have no limit on requests: the agent asks again for every reply that was cut off, until the
step's output tokens (4 million) or time run out. No paid service is used.

- **The total wins.** The limits of the steps add up to more than 10 hours, because most
  steps need far less. A panel starts only if its limit still fits, or what is left of it
  after it broke off. An agent step starts if an hour is left. What did not start is listed.
- **A failed step does not stop the others.** A server or harness that breaks off is
  continued at most twice. A question or task that has its grade is never asked again.
- **Room to answer is generous on purpose.** Each report keeps length, time and ending for
  every question, so you can work out later what a smaller limit would have given. If a
  model keeps thinking with thinking switched off, that is recorded as a finding.

## The two models

| | Small | Strong |
|---|---|---|
| Model | [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B), October 2026 | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), December 2026 |
| File | [Q4_K_M, 2.6 GB](https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/tree/51c4cb98f8a6177c32de8b520625a9e566fa5cdd) | [Q4_K_M, 37.3 GB](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/tree/beca70cfdea28322e3ed11e224848936fb0ccfc6) |
| Runs on | The first GPU | Both GPUs |
| Licence | Apache-2.0, no form to accept | Apache-2.0, no form to accept |

Both files are pinned by commit and SHA-256, and were chosen before any result of theirs on
this hardware was known.

- **Small:** the same file as in earlier runs on an Apple Silicon Mac. With thinking off, the
  settings and the reply limit are the same too, so the two machines can be compared later.
- **Strong:** 35 billion weights, of which 3 billion work on each token, so a night
  should be enough. About 23 GB go to the GPUs, more than one 24 GB card can hold with its context.
  The other 14 GB are a lookup table that llama.cpp reads from disk. It is a single file, because
  Runner refuses split ones. Its chat template is the makers' own, apart from line endings.
- **Not chosen:** Qwen3.8-27B uses all its weights on each token, and by my estimate its
  thinking would not fit in one night. Muse-Glimmer-1.5-30B does too, has no setting
  without thinking, and its card still describes a temporary way to run it until llama.cpp
  supports it.

**Open reports about Qwen4 in llama.cpp.** Long chats that reuse an earlier prompt can
start to repeat word parts beyond about 35,000 tokens
([#34331](https://github.com/ggml-org/llama.cpp/issues/34331), seen on Vulkan). That could
touch the agent tasks. Its answers also vary more between machines than those of older models
([#34491](https://github.com/ggml-org/llama.cpp/issues/34491)). So read the strong model's
agent score with care. The cost is measured either way.

## What passes

A step counts only if the server's own log shows the weights on exactly the expected GPUs,
`nvidia-smi` shows that much memory in use there, every question or task has its grade, and
the panels grade the same a second time. Running on the CPU cannot pass.

The packet passes if no step failed. 12 tasks and 104 questions measure cost. They are too
few to say which model is better.

## The forecast

Made only from finished steps, with a rough 95% range. What was not measured is withheld.

- **The 30 reference tasks:** the 12 measured ones are part of them, and the other 18 are
  taken to be like them. Beside it stands the time if every task used all it is allowed.
- **A full matched comparison of two files of one model:** 1,000 MMLU-Pro questions in four
  runs (Q8, Q4, a low-bit control, Q4 again), with thinking off and on, and the 30 tasks twice.
  It assumes that the other files are as fast. A Q8 file is slower.

## What is sent back

Reports, digests, and a hardware summary: GPU names, memory, driver, topology, OS, CPU,
Docker version. Questions, replies, commands, server logs, local paths, the host name and GPU serial
numbers stay in the output folder. If another program's error explains a failure, its text
also stays there, in `problems.txt`. The archive is not written if a report contains a
local path.

The receiver checks it offline, from a checkout of the same commit. This applies every rule
again to the raw reports, and recomputes the totals, the costs and the forecast:

```bash
python3 scripts/server_packet_b.py verify packet-b.tar.gz --commit <commit named in the handoff>
```

This proves the reports are complete and agree with each other. The archive is not signed,
so it cannot prove which machine wrote them.

## Rehearsal

`--rehearse-cpu` runs the same steps with a 1.1 GB stand-in model, very short replies and
one agent task. CI runs three of them from a clean checkout (one panel of each harness, one agent
task), kills the packet in the middle, continues it, and then forces a failure. A rehearsal
is marked as one, forecasts nothing and never counts as GPU evidence.

Not tested before the first real run: any NVIDIA GPU, both real models on this llama.cpp
build with CUDA, the BBEH steps as part of the packet, and a run of several hours.
