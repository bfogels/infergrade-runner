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

| Stage | What it does | Limit |
|---|---|---|
| `inventory` | Lists GPUs, driver, topology, memory, Docker readiness | seconds |
| `assets` | Downloads a pinned llama.cpp CUDA build (825 MB) and LFM3-1.7B Q4 (1.1 GB), installs two locked tools (about 1.3 GB) | 1 hour |
| `gpu0`, `gpu1` | Four short requests on each card alone | 2 minutes each |
| `split` | Four short requests with the model split across both | 2 minutes |
| `panel` | 30 IFBench questions on one card, then graded again offline by two scorers | 15 minutes |
| `speed` | 30 requests at 1 and at 4 at a time | 7 minutes |

Active testing stops after 30 minutes. No paid service is used.

## What passes

A stage passes only if the server's own log shows the model's weights on the
expected GPUs, `nvidia-smi` shows memory being added there, every request is
accounted for, and both regrades agree. Running on the CPU cannot pass.

The results show that the machine and the method work. They say nothing general
about LFM3 or about larger models.

## What is sent back

Reports, digests, and a hardware summary: GPU names, memory, driver, topology, OS,
CPU count. Questions, replies, server logs, local paths, the host name and GPU
serial numbers stay in the output folder. The archive is not written if a report
contains a local path.

The receiver checks it offline, which applies the rules again to the raw reports:

```bash
python3 scripts/server_packet_a.py verify packet-a.tar.gz
```

## Rehearsal

`--rehearse-cpu` runs the same stages on a CPU with shorter replies. CI does this
from a clean checkout, followed by a forced failure. A rehearsal is marked as one and
never counts as GPU evidence.

Not tested before the first real run: any NVIDIA GPU, and the exact wording of
llama.cpp's log lines on CUDA.
