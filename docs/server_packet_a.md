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
`packet-a/packet-a.tar.gz`. That file is written even if a stage fails.

**If it stops,** for a failure, Ctrl-C or a lost connection, run the same command again.
Finished stages are kept, the panel continues where it stopped, and a half-done timed
stage moves to `<stage>.unfinished-1` and runs again. If it was killed there may be no
archive yet; the next run writes one. Start in a new folder only if a message says so
or the panel has used up its own time.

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

## What passes

A stage passes only if the server's own log shows the model's weights on the
expected GPUs, `nvidia-smi` shows memory being added there, every request is
accounted for, and both regrades agree. Running on the CPU cannot pass.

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
