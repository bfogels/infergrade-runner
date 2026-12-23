# Server packet B: metered reference (experimental)

One command that measures what real capability tests cost on a Linux machine with two
24 GB NVIDIA GPUs: time, tokens, GPU-hours and cut-off replies, for a small and a strong
model. It needs no Hub, pairing or account, and publishes nothing.

**Run [packet A](server_packet_a.md) first, and this only after A has passed.**

You install the benchmark tools once, while you watch (a few minutes). Then one command runs the
night unattended: text panels and agent tasks, with limits on time, tokens, disk and traffic.

## Before the evening

| You need | Check it with |
|---|---|
| 63 GB of free disk, on a fast disk if you have the choice | `df -h .` |
| 30 GB free where Docker keeps its images (task images and the small guard image), often the same disk | `df -h /var/lib/docker` |
| A connection of 45 Mbit/s or more (25 GB in 74 minutes) | any speed test |
| Both GPUs nearly empty: 18 GB free on each | `nvidia-smi` |
| 16 GB of free memory | `free -g` |
| Docker with Compose, without `sudo`, and not rootless (the traffic is read from the host's network counters) | `docker run --rm hello-world && docker compose version` |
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

Install the benchmark tools while you watch. Their installers retry downloads on their own and report
nothing of it, so the packet cannot keep a hard limit on their traffic; that is why they are not part of the
night. About 2 GB in a few minutes. The second command also fetches the small image of the network guard
that runs beside every task (`gogost/gost`, pinned by its digest), so that no task has to fetch it:

```bash
PYTHONPATH=infergrade-runner/python/runner-core/src python3 -m infergrade.cli public-benchmark prepare
PYTHONPATH=infergrade-runner/python/runner-core/src python3 -m infergrade.cli agent-tasks prepare
```

If you forget, the run stops within seconds and prints these two commands with your paths.

**Before you leave it alone**, four things worth knowing:

- Run the two commands above, then `limits`. Read its agent-traffic lines: they are worked out for your machine.
- A connected Wi-Fi card, or a management port that states no speed, counts as 10 Gbit/s. That leaves the agent
  steps out, and `limits` says so. Unplug or disable what you do not use, or accept the text panels alone.
  A card is left out only when the kernel itself says it is down (no carrier, switched off, not operating). One
  whose state cannot be read counts, at its rated speed. If the cards cannot be listed at all, the agent steps
  do not start and `limits` says so; the text panels are measured all the same.
- A kill in the few seconds between Harbor writing a task's grade and the Runner saving it ends that agent step
  for good: the grade is kept, never asked again, and the step cannot be completed in this folder.
  The same holds if a task's result files cannot be read when Harbor ends (a full or failing disk, changed
  permissions), or if a folder of a task the server answered is missing: nothing is recorded as "no result",
  the step stops, and nothing more runs in it until the files can be read.
- A task that the model answered gets no second answer, whatever then took its grade: a deadline, a network that failed
  under its tests, or a lost result file. The step then has no score in this folder. One case is different: a task
  that was cut off while the agent still worked starts again from the beginning, as with Harbor's own resume. That is after
  your Ctrl-C, when the packet's hours run out, when the server exits, or when disk space runs low. (Nothing stops a step
  when memory runs low on Linux.) The report counts these in `cut_short_after_replies`. After a kill in the middle of a task the traffic is unknown, and after the
  step's own limit (5 hours, tokens or traffic) nothing is left to spend. Then the step cannot go on in this folder.
- The tests run in the agent's own container, and Harbor 0.30.0 (read from its source) copies their results out when they
  are over. A program the agent leaves running could delete the test listing before that, which costs the grade, or write
  the reward itself; that is Harbor's shared-verifier design, upstream of this packet. Keep the packet's
  folder private, and do not tidy it while it runs. `docs/agent_tasks.md` has the details.
- The agent steps need `ps`, which lists the running programs. If it cannot, they do not start, because nothing would show
  that no other model server ran beside them.
- If Docker is slow to list its networks (two listings of about 0.4 s each, back to back), the traffic of that
  task counts as unknown and the step stops. It does not fail anything; it ends the step early.

Show every step and its limits without starting any work.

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

**Stay for about 20 minutes** if you can. By then it has checked the machine, measured your connection and
told you how much agent traffic could pass its allowance on your line. Then go to bed.

Keep `packet.json` together with all step folders and counters. Even before the first
archive, the packet needs that checkpoint to know how much time remains. If it is missing
beside earlier work, or a measured report or regrade has changed, the command stops before
preparation or archive replacement. If the archive is present, the checkpoint must cover
its completed steps and time, and the download counters must cover its recorded transfers.
Preserve the folder and check the original files. The same goes for a step's own folder: if it
cannot be listed completely, or holds a link where a checkpoint, a report or a task folder
belongs, the step is refused and nothing is moved aside or started afresh.

Keep the same server binary and the shared libraries next to it. Packet B checks
their digests before fetching another model. New packets store the library digest
in `server_libraries_sha256`. For older packets, verification compares the library
digests the reports supply. A missing digest cannot establish a match. Libraries
outside the server directory are outside this check.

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
| 1 | Check the machine and tools, fetch the small model (2.6 GB) | 25 minutes, plus about 8 minutes at 45 Mbit/s |
| 2 | Small model, thinking off: IFBench 30, MMLU-Pro 28, BBEH mini 46 | 15, 15 and 30 minutes |
| 3 | Fetch the strong model (21.7 GB) | about 65 minutes at 45 Mbit/s |
| 4 | A short check of the strong model (below), before any of its steps | 15 minutes |
| 5 | Strong model, the same three panels | 15, 15 and 60 minutes |
| 6 | **Strong model, 12 Terminal-Bench 2.1 tasks** with Harbor and Terminus 2 | 5 hours |

Each step has 5 more minutes for checking files and grading again. **These limits fit within
10 hours,** so at 45 Mbit/s (44.7 by the sum, before protocol overhead) the first night fits even if every step needs all its time. It stops
after 10 hours in any case. I expect 5 to 9 hours. That is an estimate, not a measurement.

- **A failed step does not stop the others.** If the strong model cannot be fetched, the small
  one is still measured.
- **What breaks off is continued at most twice** by itself, over all runs. A panel has room in its token
  budget for three replies lost in broken attempts. When that is used up, its checkpoint is kept and it can
  only be measured again in a new folder. What has a grade is
  never asked again. A task container that fails to start before any network exists is an ordinary try
  without a grade in which the model never answered, and gets its one more try.
- **An agent step has to match its conditions.** The packet works out the record of the conditions (`protocol`) from its
  own request and the recorded tries. A step whose report says anything else, or says nothing, is not measured.
- **An agent step that was cut off still counts for cost,** also the usual stop by the 5-hour limit in the
  middle of a task. The interrupted try's time and tokens are charged, its finished tasks are reported, the
  others are named, and the forecast is marked "from a part".
- **If time runs out,** the last lines say so and give the exact command with more hours. Repeating the old
  command would do nothing. `--hours` is the total for the folder and can only be raised.

`limits` also lists requests, tokens and GPU-hours. Requests in the agent tasks have no limit of their own,
because the agent asks again for every reply that was cut off. Tokens, time, disk and traffic stop those steps.
No paid service is used.

**Download accounting**

The default server run allows 1.5 times each pinned model or runtime file's size in response
data over all attempts. It reserves bytes on disk before reading them. A read that raises an
error can use up its entire reservation. The allowance excludes protocol overhead and earlier tool
preparation. Use `limits` to see the total for the selected steps.

The disk check counts a model file or its resumable partial only if the remaining
steps need that model. A model left over from a skipped step cannot reduce the
space required for a different file. Each transfer checks free space again after
checking the cached file's digest.

Keep the assets and their counters together with the packet. Before resuming, the packet
checks the file and tool totals separately against the last checkpoint. It also checks
the limit for each model and runtime archive, including cached files. A larger reservation
can survive a crash. Once a step records the bytes reserved for each pinned file, a smaller
counter stops the run even if another download grew by the same amount. Invalid counters,
oversized partial downloads and totals over budget also stop the run.

New archives include the pinned file counters. Offline verification checks their limits
and whether they fit within the file total. Older archives retain their aggregate checks.
Neither format independently records the history of each download.

**Agent traffic.** Each agent step may use 20 GB of task traffic: images (counted at their unpacked size,
more than what is downloaded) and everything the task containers send and receive. It is read from this
machine's own counters for the task's network, in its own thread, at least every second, measured from the
moment one reading begins to the end of the next; a longer gap makes the traffic unknown. The first reading of
a task's network is measured the same way from the last listing that proved the network absent. A task's network may take up to 10 minutes to appear while Docker starts the
containers; the wait costs the limit nothing, because the counters count from the network's creation and the
first reading takes all of it. A task with no network after 10 minutes makes the traffic unknown. Each task's network also lives a moment after its last reading: that moment, from the last reading to the
removal of the network that the packet sees, is charged as if the card ran at its full rated speed in both
directions, for every task; a network that cannot be seen removed makes the traffic unknown, and so does a
Docker that does not answer the removal. When the step is stopped, the running task is removed, which may take 5 seconds;
a longer removal also makes the traffic unknown. Up to 6 seconds of traffic can therefore pass after the
stop, in both directions at the full rated speed of all your network cards together that are not known to be
down (two 1 Gbit/s cards count as 2 Gbit/s, bonded or not; a card whose state cannot be read counts). So the step stops earlier, by exactly that much, and the 20 GB hold
even in that worst case: at 1 Gbit/s it stops at 18.5 GB, at 2 Gbit/s at 17 GB, at 2.5 Gbit/s at 16.25 GB.
At 6,666 Mbit/s or more together, which includes a single 10 Gbit/s card and a plugged card that states no
speed (then 10 Gbit/s is assumed), more than half the allowance would go to the reserve, so the agent steps do
not start; `limits` and the closing lines say so, and that no command on this machine changes it. If the guard
image is not here, the run fetches it before the first task, after checking the limits and within the time
left, and charges it like a task image. The speed and the stop
are worked out again whenever a step starts or continues, so a resume on a faster card stops earlier. `limits`
and the start of the run print the figures for your machine.

**What this limit cannot bound:** it is sampled, not a quota in the network. Docker's own image downloads are
estimated, not counted: each is booked at the image's unpacked size, once, with 2 GB set aside before it starts,
and Docker's own retries are not seen. Traffic over another network than the task's own (Docker's own work,
other programs on the machine) and traffic between containers on this machine are not counted. And when a
reading comes late or a removal takes too long, the traffic is marked unknown and the step stops, but that
mark cannot undo what already passed: it says the limit may have been passed, it does not prevent it.

A try without a grade, interrupted or not, is charged with its known time and tokens in the forecast; if
they are not known, the forecast is withheld. A task stopped this way gets no grade and never counts as failed. If the network cannot be counted (no
counter, a counter that goes backwards, a gap or a removal that is too long), traffic is unknown for the rest
of the step, which then stops: it can no longer show that it kept its limit. A task that ended before any
network existed, in which the agent did nothing and which the server never answered, moved no task traffic and
does not make it unknown. If the agent worked or the server answered without a counted network, also in
replies the log shows only later, the traffic is unknown for the rest of the step.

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
The last lines always give the command that measures what was left out. A step that failed stays on record
as failed, also if you leave it out later.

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
  Its makers publish a Terminal-Bench 2.1 score with Terminus 2, but **it is not comparable with ours:** they
  used temperature 1.0 and top_p 1.0 (we use the general settings from the same card, 0.6 and 0.95), a changed
  chat template, a modified Harbor, a 128K context, 4 hours per task and 32 CPUs.
- **Why not the newer Qwen4-35B-A3B:** three open llama.cpp reports concern it: crashes and broken text on CUDA
  ([#33871](https://github.com/ggml-org/llama.cpp/issues/33871), one of them on two GPUs under Linux), repeated
  word parts in long chats ([#34331](https://github.com/ggml-org/llama.cpp/issues/34331)), and answers that vary more
  between machines ([#34491](https://github.com/ggml-org/llama.cpp/issues/34491)). It would also read 14 GB of its
  weights from disk while it works. An unattended night needs a model that works more than the newest one.
- **Not free of reports either:** Ornith uses the same design as Qwen3.6, and
  [#34998](https://github.com/ggml-org/llama.cpp/issues/34998) (open, no replies yet) reports Qwen3.6-35B-A3B falling
  into repetition after about 2,000 tokens, then replies of 1 to 3 characters, on builds from b13171, which
  includes our b13368. It was seen once, on Windows with a laptop RTX 3070 and a compressed (q8_0) cache, which
  this packet does not use. Nobody has confirmed it for Linux, two cards or Ornith. It may apply.
- **So the strong model is checked before its long steps:** load it on both cards as the agent step will, read
  one prompt of about 60,000 tokens, write three replies of up to 1,024 tokens, grade nothing. If the server dies, a reply is a run of
  one repeated character, or every reply is cut off, the strong steps do not start and the reason is recorded;
  the small model's steps are unaffected. This notices replies of one character and loops that run to the
  limit. It would not notice a loop that ends before the limit, or one that starts only later in a long agent
  session; that would show in the agent step as cut-off or unreadable replies.
- **Not chosen:** Qwen3.8-27B and Muse-Glimmer-1.5-30B use all their weights on each token, and by my estimate
  would not fit in a night.

## What counts

A step counts only if the server's own log shows, for every time the server was started, at least the size
of the model's layers on exactly the expected GPUs, `nvidia-smi` shows that much memory in use on each of them, every question or task has its
grade, and the panels grade the same a second time. Running on the CPU cannot pass. If a model keeps
thinking with thinking switched off, that is recorded as a finding.

The 104 questions and the optional 12 tasks measure cost. They are too few to say which model is better.

**The forecast** is for the 30 reference tasks, of which the 12 are part, with a rough 95% range. Beside it stands
the time if every task used all it is allowed. What was not measured is withheld.

Every recorded try of a task counts toward its time and tokens, interrupted ones included. The token limit
also includes the allowance for unfinished replies, and it holds for the server log's own total as well as for
the tries' total: a step whose log shows more than the limit is not accepted, and a finished step whose log
total is not known is not accepted either. Where the two totals differ within the limit, the step stands and
its cost figures are withheld. An unknown duration withholds the time total and the
forecast. A try whose container or agent setup failed has one, and so have runs from an older Runner, which kept no
record of interrupted tries. If an agent received more tokens than the log shows, the step stands too, and its token
total and forecast are withheld. From a part of such a step only the token figures are withheld. A forecast from
the graded part of a step is marked "from a part", charges the try that was cut off, and is rather too low,
because long tasks are the likeliest to be cut off.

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
one agent task. Its agent step may take 2,100 s and 40,000 tokens, more than the task's own limits (900 s for
the agent, 900 s for its tests, and setup), so that a slow machine ends with a task graded "out of time" rather
than a step cut off; these are rehearsal settings only and do not change the real night's limits. It may use 5 GB, about twice what the task's images and tools need. Because
GitHub's machines state no network card speed, the rehearsal assumes 100 Mbit/s instead of 10 Gbit/s, which
sets its stop at 4.85 GB; a real night never assumes a slower card than its own. CI runs three of them from a clean checkout (one panel of each harness, one agent
task), kills the packet in the middle, checks the archive it left, continues, and then forces a failure. A
rehearsal is marked as one, forecasts nothing and never counts as GPU evidence.

Not tested before the first real run: any NVIDIA GPU, both real models on this llama.cpp
build with CUDA, the check of the strong model on CUDA, the traffic counters on a machine other than GitHub's,
the BBEH and thinking-on steps as part of the packet, and a run of several hours.
