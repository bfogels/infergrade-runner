# Server packet B: metered reference (experimental)

One command that measures what real capability tests cost on a Linux machine with two
24 GB NVIDIA GPUs: time, tokens, GPU-hours and cut-off replies, for a small and a strong
model. It needs no Hub, pairing or account, and publishes nothing.

**Run [packet A](server_packet_a.md) first, and this only after A has passed.**

You start it in the evening. In the morning you have a file to send back, or a message that
says what went wrong and which command goes on.

## Before the evening

| You need | Check it with |
|---|---|
| 62 GB of free disk, on a fast disk (NVMe) if you have the choice | `df -h .` |
| 30 GB free where Docker keeps its images, often the same disk | `df -h /var/lib/docker` |
| A connection of 40 Mbit/s or more (25 GB in 84 minutes) | any speed test |
| Both GPUs nearly empty: 18 GB free on each | `nvidia-smi` |
| 16 GB of free memory | `free -g` |
| Docker with Compose, without `sudo` | `docker run --rm hello-world && docker compose version` |
| Python 3.12 or 3.13 with `venv` (packet A also takes 3.11, the agent tasks do not) | `python3.12 -m venv /tmp/venv-test` |

- **"Permission denied" from Docker?** Join its group with `sudo usermod -aG docker $USER`, log out,
  log in again, and check again. Members of that group can control the whole machine.
- **No Python 3.12?** Ubuntu 24.04 has it: `sudo apt install python3.12 python3.12-venv`.
- **No Docker?** Add `--skip agent`. That leaves out the most useful part.

The agent tasks run commands that a model wrote. They run inside containers, with no home
folder, credentials or Docker socket, but with Internet access. Docker is the only wall, so
use a machine that holds nothing sensitive. [Details](agent_tasks.md#isolation).

## Start it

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

`tmux` keeps the run alive when your connection or terminal closes:

```bash
tmux new -s packet-b
```

```bash
python3 infergrade-runner/scripts/server_packet_b.py run --output packet-b
```

**Stay for about 20 minutes.** By then it has checked the machine, installed the tools and
measured your connection, and it says so if the night will not work out.

| You want to | Do this |
|---|---|
| Leave it running and go | Press Ctrl-B, then D |
| Come back | `tmux attach -t packet-b` |
| See how far it is | Come back as above. Each step prints its progress |
| Stop it | Ctrl-C once, then wait up to three minutes. It writes its archive |
| Go on after a stop, a crash or a reboot | The same `run` command. Finished steps are kept |

**Send back** `packet-b/packet-b.tar.gz`. It is written again after every step, so there is one
even if the machine restarts in the night.

## The first night

| Order | What | At most |
|---|---|---|
| 1 | Check the machine, install the tools, fetch the small model (2.6 GB) | about 35 minutes at 40 Mbit/s |
| 2 | Small model, thinking off: IFBench 30, MMLU-Pro 28, BBEH mini 46 | 15, 15 and 30 minutes |
| 3 | Fetch the strong model (21.7 GB) | about 75 minutes at 40 Mbit/s |
| 4 | Strong model, the same three | 15, 15 and 60 minutes |
| 5 | **Strong model, 12 Terminal-Bench 2.1 tasks** with Harbor and Terminus 2 | 5 hours |

Each step has 5 more minutes for checking files and grading again. **These limits add up to
10 hours,** so at 40 Mbit/s the first night fits even if every step needs all its time. It stops
after 10 hours in any case. I expect 5 to 9 hours. That is an estimate, not a measurement.

- **A failed step does not stop the others.** If the strong model cannot be fetched, the small
  one is still measured.
- **What breaks off is continued at most twice** by itself, over all runs. What has a grade is
  never asked again. An agent task that was interrupted starts over.
- **An agent step that was cut off still counts for cost.** Its finished tasks are reported, the others are
  named, and the forecast says that it comes from a part.
- **If time runs out,** the last lines say so and give the exact command with more hours. Repeating the old
  command would do nothing. `--hours` is the total for the folder and can only be raised.

`limits` also lists requests, tokens and GPU-hours. Requests in the agent tasks have no limit of their own,
because the agent asks again for every reply that was cut off. Tokens, time, disk and traffic stop those steps.
No paid service is used.

**Traffic: at most 66 GB in the first night and 20 GB more in the second,** every retry counted.

| What | Needed | At most |
|---|---|---|
| Model and server files | 25 GB | 38 GB |
| Benchmark tools | about 1.5 GB | 8 GB |
| Each agent step: task images, test tools, and whatever the model fetches | about 3 GB | 20 GB |

- The 12 images are 2 GB to download. They are counted at their unpacked size, which is more. In a first pass over 28 tasks
  with the reference solutions, a task fetched 60 MB on average and 500 MB at most. The rest is room for a model that installs
  large packages.
- Agent traffic is read about once a second from this machine's own network counters. Nothing inside the task is
  touched. When it is used up, the running task is cut off within a few seconds. At 1 Gbit/s about half a GB can pass in
  that time, so the limit can be exceeded by that much. The report shows the longest gap between two readings.
- A task cut off this way gets no grade. It never counts as failed. Finished tasks stay, with their cost.

## The second night

When the first night is done, its last lines give this command with your paths:

```bash
python3 infergrade-runner/scripts/server_packet_b.py run --output packet-b --second-night --hours 20
```

It adds the three panels with **thinking on** and the makers' own settings, for both models, then the 12 agent
tasks with the small model. Replies may have 32,768 tokens. The limits are long (2 to 4.5 hours per panel), so
that even full-length replies end in time at 95 tokens per second. I expect 5 to 9 hours. A panel starts only
if its whole limit still fits into the 20 hours, and what did not start is listed.

`--skip` leaves steps out, in both nights: `--skip agent`, `--skip strong`, `--skip bbeh small-agent-native`.
A step that failed stays on record as failed, also if you leave it out later.

## The two models

| | Small | Strong |
|---|---|---|
| Model | [Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B), October 2026 | [Ornith-1.5-35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B), August 2026 |
| File | [Q4_K_M, 2.6 GB](https://huggingface.co/Xylolabs/Spark-X2.6-4B-GGUF/tree/51c4cb98f8a6177c32de8b520625a9e566fa5cdd) | [Q4_K_M, 21.7 GB](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF/tree/12393612fd4f730ff5aadc23e9b8f9648aa49ceb), from its makers |
| Runs on | The first GPU | Both GPUs, all of it |
| Licence | Apache-2.0, no form to accept | MIT, no form to accept |

Both files are pinned by commit and SHA-256, and were chosen before any result of theirs on
this hardware was known.

- **Small:** the same file as in earlier runs on an Apple Silicon Mac. With thinking off, the
  settings and the reply limit are the same too, so the two machines can be compared later.
- **Strong:** 35 billion weights, of which 3 billion work on each token, so a night should be enough.
  Its makers publish a Terminal-Bench 2.1 score with the same agent, although with more time and context
  than here.
- **Why not the newer Qwen4-35B-A3B:** three open llama.cpp reports concern it: crashes and broken text on CUDA
  ([#33871](https://github.com/ggml-org/llama.cpp/issues/33871), one of them on two GPUs under Linux), repeated
  word parts in long chats ([#34331](https://github.com/ggml-org/llama.cpp/issues/34331)), and answers that vary more
  between machines ([#34491](https://github.com/ggml-org/llama.cpp/issues/34491)). It would also read 14 GB of its
  weights from disk while it works. An unattended night needs a model that works more than the newest one.
- **Not free of reports either:** Ornith uses the same design as Qwen3.6, and
  [#34998](https://github.com/ggml-org/llama.cpp/issues/34998) describes looping replies of that model in newer
  builds, on Windows with a compressed cache that this packet does not use.
- **Not chosen:** Qwen3.8-27B and Muse-Glimmer-1.5-30B use all their weights on each token, and by my estimate
  would not fit in a night.

## What counts

A step counts only if the server's own log shows at least the size of the model's layers on exactly the
expected GPUs, `nvidia-smi` shows that much memory in use on each of them, every question or task has its
grade, and the panels grade the same a second time. Running on the CPU cannot pass. If a model keeps
thinking with thinking switched off, that is recorded as a finding.

12 tasks and 104 questions measure cost. They are too few to say which model is better.

**The forecast** is for the 30 reference tasks, of which the 12 are part, with a rough 95% range. Beside it stands
the time if every task used all it is allowed. What was not measured is withheld.

Both recorded tries of a repeated task count toward its time and tokens. The token
limit also includes the allowance for unfinished replies. An unknown duration withholds
the time total and the forecast. An interruption without a trial record leaves both time
and token totals unknown, even if a later try earned a grade. A forecast based on just
the graded part of a step counts only those tasks and their recorded retries.

SciCode is not part of this packet yet.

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

## Clean up

- **Containers after a kill or a reboot:** the next run removes them. To do it yourself:
  `docker ps -aq --filter label=infergrade.agent-run | xargs -r docker rm -f`
- **After you have sent the archive,** remove the models, results and private logs (about 30 GB) with
  `rm -rf packet-b`, and the benchmark tools (about 2 GB) with `rm -rf ~/.cache/infergrade/harness`. Delete the
  tools only if you do not want to repeat or check these runs.
- Task images are removed after each task.

## Rehearsal

`--rehearse-cpu` runs the same steps with a 1.1 GB stand-in model, very short replies and
one agent task. CI runs three of them from a clean checkout (one panel of each harness, one agent
task), kills the packet in the middle, checks the archive it left, continues, and then forces a failure. A
rehearsal is marked as one, forecasts nothing and never counts as GPU evidence.

Not tested before the first real run: any NVIDIA GPU, both real models on this llama.cpp
build with CUDA, the BBEH and thinking-on steps as part of the packet, and a run of several hours.
