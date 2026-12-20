# Server packet A: first touch (experimental)

One command that checks whether a Linux machine with two NVIDIA GPUs is ready for
later benchmark runs. It needs no Hub, pairing, account or Docker, and publishes
nothing.

**Needs:** Linux on x86_64, an NVIDIA driver from R525 (R570 or newer recommended),
`git`, Python 3.11 to 3.13 with `venv` (or `uv`), 12 GB of free disk, 4 GB free on
each of the first two GPUs, and no other model server running.

```bash
git clone https://github.com/bfogels/infergrade-runner.git
```

```bash
git -C infergrade-runner checkout <commit named in the handoff>
```

```bash
python3 infergrade-runner/scripts/server_packet_a.py run --output packet-a
```

It prints each stage and ends with the one file to send back:
`packet-a/packet-a.tar.gz`. A failed stage normally produces this file too.

**If it stops,** for a failure, Ctrl-C or a lost connection, run the same command again.
Finished stages are kept, the panel continues where it stopped, and a half-done timed
stage moves to `<stage>.unfinished-1` and runs again. If it was killed there may be no
archive yet; the next run writes one. Start in a new folder only if a message says so
or the panel has used up its own time.

Keep the whole folder together. The command stops before testing or replacing the
archive if `packet.json` is missing beside earlier work, finished reports disagree with
it, or an interrupted speed report shows more time than its checkpoint covers.
If the archive is present, the checkpoint must also cover its completed stages and
active time. If `panel/run.json` disappears after the panel left a report, server log
or GPU reading, or after the archive included it, the command stops before it can ask the
same questions again. If the checkpoint goes missing beside panel evidence during
a retry, the command keeps the previous archive. Its copy of `panel/run.json`,
if present, can predate the interruption. Do not send that archive as the result
of the retry.

If the panel finished answering but stopped before saving its GPU reading, a retry
moves the whole panel to `panel.unfinished-1` or the next free number. If the
new start fails because the machine is busy, retry normally once it is free.

If another interruption leaves a missing checkpoint warning, preserve the whole
folder. Only if the completed panel was moved aside and no new panel work started,
copy `panel.unfinished-1/run.json` (use the matching numbered folder) back to
`panel/run.json`, creating `panel/` if needed. Keep the original in place and
rerun the same command. Never combine a checkpoint with another attempt's report,
server log or GPU reading. If the matching files cannot be recovered, start in a
new folder.

When resuming an incomplete panel, the command saves its old GPU reading as
`panel-gpu.json.unfinished-1` (or the next free number). Only the new measurement
can support the resumed panel.

| Stage | What it does | Limit |
|---|---|---|
| `inventory` | Lists GPUs, driver, topology, memory, Docker readiness | seconds |
| `assets` | Downloads a pinned llama.cpp CUDA build (825 MB) and LFM3-1.7B Q4 (1.1 GB), installs two locked tools (about 1.3 GB) | 1 hour |
| `gpu0`, `gpu1` | Four short requests on each card alone | 2.5 minutes each |
| `split` | Four short requests with the model split across both | 2.5 minutes |
| `panel` | 30 IFBench questions on one card, then graded again offline by two scorers | 17 minutes |
| `speed` | 30 requests at 1 and at 4 at a time | 7.5 minutes |

A stage is stopped at its limit. All active testing together, including earlier
attempts, may take 45 minutes; a stage that might not fit does not start. A run
without trouble should take well under 30 minutes. No paid service is used.

The runtime and model share a 2.5 GB download budget across attempts in this
folder. Keep `assets/download-bytes.json` with the checkpoint. Before a request,
the runner reserves the size of the file plus up to one byte to detect excess
data. A clean short response costs only the bytes read. An interrupted request
can consume its entire reservation. A retry downloads each missing file
in full. It checks that all missing files fit the remaining budget before
starting either request. Digest-verified cache hits use no additional bytes.

The counter covers response bodies for those two pinned files. The two locked
tool installs are separate and estimated at about 1.3 GB. Older packets without
a counter can still be verified at their recorded revision. This reader can
reuse verified files in a legacy folder but cannot start new asset downloads
there. Preserve the folder if a counter is missing or inconsistent.

## What passes

A stage passes only if the server's own log shows the model's weights on the
expected GPUs, `nvidia-smi` shows memory being added there, every request is
accounted for, and both regrades agree. Running on the CPU cannot pass.

Each timed load must reach its requested peak number of simultaneous
requests. This checks the peak only. Levels run one after another, so both
the sum of their drain times and the span from first request to last reply
must fit the reported wall time, allowing 5 ms for clock rounding. The
stage allows five seconds after the client deadline for shutdown.

The active clock includes work from earlier attempts. Each speed stage must
cover its measured run, and the panel stage must cover its final attempt.
If a restart only regrades a completed panel, the stage result records
`regrade_only` and all panel attempts count against earlier active time.
The check allows 51 ms for rounding stage and report durations.

The results show that the machine and the method work. They say nothing general
about LFM3 or about larger models. LFM3-1.7B sometimes writes its thinking into the
answer even with thinking switched off. The reports say so, and then give no
first-answer time for that load level.

## What is sent back

Reports, digests, and a hardware summary: GPU names, memory, driver, topology, OS,
processor model and CPU count, and each card's memory, use, power and temperature during the timed stages. Questions, replies, server logs, local paths, the host name and GPU
serial numbers stay in the output folder. If another program's error explains a
failure, its text also stays there, in `problem.txt`, and the archive holds only a
short reason. The archive is not written if a report contains a local path.

The receiver checks it offline, which applies the rules again to the raw reports:
the commit and code version, the exact requests, model, server and panel, every item
and request with its measurements, summaries recomputed from them, and both regrades.
Run it from a checkout of the same commit.

```bash
python3 scripts/server_packet_a.py verify packet-a.tar.gz --commit <commit named in the handoff>
```

This proves the reports are complete and agree with each other. The archive is not
signed, so it cannot prove which machine wrote them.

## Rehearsal

`--rehearse-cpu` runs the same stages on a CPU with shorter replies. CI does this
from a clean checkout, kills it in the middle of the panel, continues it, and then
forces a failure. A rehearsal is marked as one and never counts as GPU evidence.

Not tested before the first real run: any NVIDIA GPU, and the exact wording of
llama.cpp's log lines on CUDA.
