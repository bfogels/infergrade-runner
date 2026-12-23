# Private IFBench pilot on Linux

Experimental and awaiting review. The model-free fixtures exercise the controls. Actual upstream parity, Linux process ownership, CUDA, timing, and model quality remain untested. Nothing here starts a Hub job, prepares assets or publishes results.

The first target is **one 300-item Spark run**. A passing separate CUDA [Packet A](server_packet_a.md) from `36c9adb809bf2ddc47c5ce84fdbf1563986ebe27` is a prerequisite. Its short LFM3 screen contributes no answers. This script reads the archive using Runner's Packet A verifier and binds the binary and adjacent library digests to it. Both the archive and local receipts are unsigned. They can show consistency, never authenticate hardware or defeat wholesale fabrication.

## Fixed design

The only sources for this new script are integrated Runner at `1d36412bb6398c08cfd0d66e78938961298d65f3` and its checked-in pins. See `scripts/server_packet_b.py` for the two GGUF digests, model-card revisions, samplers and minimum weights per device. `plan` prints those values. There is no fallback or user-selectable subset. LFM3 lacks an independently established reference sampler here.

| Order | Q4_K_M model | Devices | Seed | Temperature | Top p | Top k |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | Spark-X2.6-4B | 0 | 1 | 1 | 0.95 | 0 |
| 1 | Ornith-1.5-35B-A3B | 0 and 1 | 1 | 0.6 | 0.95 | 20 |
| 2 | Spark-X2.6-4B | 0 | 2 | 1 | 0.95 | 0 |

All cells are **pilot only**. The repeat gets a fresh server, work directory and seed. The full IFBench file includes previously screened questions. No family or item here is reserved confirmation evidence. No lineage, transfer, relative quality, ranking, recommendation or composite follows. Report strict and loose prompt-level results separately with descriptive Wilson intervals. Keep cutoffs and empty answers in the denominator. Thinking is requested on with `reference_v1`. Template response, inline tags and reasoning fields describe observations. A missing trace cannot establish thinking off.

Runner verifies `runtime/public_harness/harnesses.json`, the prepared EvalScope 1.16.0 installation and Ai2 scorer at `36e538d6c7fd293a810c662db36f2e359f87855d`. It requires the integrated IFBench_test.jsonl SHA-256 `a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85`, all unique keys and prompts in file order and the existing 30-row digest. It passes the original rows to EvalScope. A serial loopback relay checks the actual incoming JSON and forwards the original bytes. It refuses streaming, unexpected switches, a wrong next question and duplicate generations. The managed server's tokenized template must leave room for the full reply. Each attempt needs its own process, device memory, layer offload, weight, sampler and generation evidence when it supplies replies.

## Limits and stopping

- One attempt per invocation, three attempts per cell including failed preflights after reservation. The whole cell allows 300 forwarded generations, 49,152 context tokens per slot, 16,384 input and 32,768 output tokens per reply. Across all three cells that is at most 900 generations, 14,745,600 input and 29,491,200 output tokens. Control probes do not generate answers.
- Four hours per cell across attempts including startup, with 45 seconds held back for cleanup. At most 12 hours of booked execution and 16 assigned GPU-hours across this folder. Each exchange has a 1,200-second absolute deadline. A 1,500-second gap without a delivered reply stops the harness. These are ceilings, not a forecast. Offline verification, copying and filesystem work outside the attempts take additional time. Each regrade subprocess has a separate 900-second timeout, up to two per completed cell per invocation.
- Every launch and progress check needs over 4 GiB free and under 4 GiB of pilot files. This sampled stop can overshoot between checks. Allow additional space for assets and scratch regrades. Use a separate quota if the host needs a hard storage boundary.
- On an orderly interruption, repeat the identical command only if the original attempt closed with a consistent prefix. It reuses the earlier EvalScope prediction cache within that cell. No automatic retry or replacement draw. Keep failed and stopped cells. A missing receipt, changed log, ambiguous in-flight call or unclosed reservation after a kill blocks continuation. Preserve the whole private folder for review. Starting over or rolling back a folder would evade its accounting.
- Exit 0 means the planned series is complete, 3 means work remains (including after the first successful component), and 2 means refusal. A cell with missing grades cannot contribute a score. Each complete cell must pass fresh per-item checks with both EvalScope and the authors' unchanged script against the pinned source before any later cell or export.

## Future Linux rehearsal

Only after separate clearance and clean local provisioning. Use the reviewed checkout, a private account with no credentials, and outbound networking disabled except loopback. The script has no acquisition step. Use a dedicated prepared cache, an existing Packet A archive, its original b13368 CUDA executable and libraries, and the exact local model files named by `plan`. This Bash example takes their absolute paths from the environment. Keep `PILOT` separate from the cache. Only Spark needs to be present for the first cell.

```bash
python3 -I -B -S scripts/ifbench_pilot.py plan
common=(--packet "$PACKET_A" --cache "$PRIVATE_CACHE" --output "$PILOT")
python3 -I -B -S scripts/ifbench_pilot.py run "${common[@]}" --binary "$LLAMA_SERVER" --models "$GGUF_DIR"
python3 -I -B -S scripts/ifbench_pilot.py verify "${common[@]}"
python3 -I -B -S scripts/ifbench_pilot.py export "${common[@]}" --destination "$RETURN_JSON"
python3 -I -B -S scripts/ifbench_pilot.py verify "${common[@]}" --destination "$RETURN_JSON"
```

The next `run` continues the first unfinished cell in order. Keep original prompts, answers, native logs, paths, process IDs and all private files on the host. Export creates a new allowlisted JSON file outside the pilot folder with aggregate costs, attempt outcomes, item grades and timings, public pins and digests. It does not transmit anything. Verify an export against the matching private state before advancing. Later progress changes the expected export.

Before any evidence claim, compare actual request bytes and grades to the pinned upstream commands, including metadata, reasoning representation, sampler logs, token counts and cached continuation after interruption. Check Linux listener ownership and GPU attribution on each attempt. A schema or runtime mismatch must stop the pilot for review.

## First Spark cell on the Packet A host

Review candidate only. Start with the separately approved, clean preview checkout and keep the Packet A checkout and evidence intact. Use the same ordinary Linux account with the original assets in `~/infergrade-4090/packet-a`. Keep other model servers and benchmarks stopped for the run. Spark uses GPU 0 alone, with at least 8,000 MiB free. The earlier two-card check covers Packet A only.

From the preview checkout, check the packet before downloading anything. Only the provision command needs internet. Use a private, executable filesystem with at least 15 GB free, Python 3.11–3.13, and uv or venv. The tools have 20 minutes and the 2.60 GB Spark file has three hours to download. Allow up to 1.5 times the model size in transfers. Package-manager traffic has no hard byte cap, so use an unmetered connection or an external quota. Provision once into a fresh `~/infergrade-4090/spark-cache`. If it stops, keep the cache for review.

```bash
python3 -I -B -S scripts/ifbench_prepare.py inspect
python3 -I -B -S scripts/ifbench_prepare.py provision
```

After successful preparation, disable outbound access for the workload while retaining loopback. Keep SSH connectivity. The scripts set offline preferences for the harness but do not isolate the host network. Run from a persistent terminal. No model download, publishing or Hub connection is part of this step.

```bash
python3 -I -B -S scripts/ifbench_first.py run
```

This wrapper stays on Spark seed 1 even when run twice. A successful run includes both offline regrades. Exit 0 means only this first cell verified. Exit 3 means incomplete and exit 2 means refused. On either, retain the evidence and report the short status before retrying. Use `verify` in place of `run` to recheck without generating. Keep `spark-cache-first` and its private logs local. Share only the terminal summary. Time per task is the charged attempt time divided by 300, including startup and interruptions but excluding separate offline regrades.
