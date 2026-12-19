# Public benchmark lane (experimental)

Runs a pinned, unmodified public benchmark harness against one local model
server, then regrades the saved replies offline. Runner starts or attaches to
the server, calls the harness's own command line, reads its logs and counts
outcomes. The harness writes every prompt and grades every reply.

Results stay on this machine. They are not result bundles, feed no score and
appear in no ranking. Today there is one panel: 30 fixed IFBench questions
through EvalScope 1.16.0. Thirty questions test the machinery, not a model.

## Use it

```bash
infergrade public-benchmark prepare
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark run --request-file request.json --output runs/one --resume
infergrade public-benchmark rescore --output runs/one
```

`prepare` is the only step that uses the network. It installs the locked harness
(about 675 MB, Python 3.11 to 3.13) under `~/.cache/infergrade/harness`, or
`INFERGRADE_HARNESS_CACHE_DIR`. macOS and Linux only.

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

To use a server you already run, give `"model": {"label": "..."}` and
`"server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "..."}`.
Loopback only. Runner leaves that server running and labels the result
`community_observation`.

Unknown fields are refused. There is no simulated mode.

| Exit | Meaning |
|---|---|
| 0 | Every scheduled item was answered and graded, or the regrade matched |
| 2 | Refused or failed; nothing to score |
| 3 | Stopped early; `--resume` continues it |
| 4 | The regrade did not match |

## What is checked

- **Same questions.** A panel is a list of item ids chosen by a written rule
  before any model ran. Every saved reply and grade must carry the pinned item's
  id and question, and each grade must be for the saved reply.
- **Same harness.** Every installed harness file is compared with the published
  package on each run. Scorer and data files have fixed digests.
- **Same requests.** A test compares all 30 request bodies with a plain EvalScope
  call that loads the dataset itself. They are identical.
- **Settings that took effect.** A managed server must confirm its context size,
  its chat template and its GPU layers, or no question is asked.
- **One outcome per item.** Missing, repeated and failed items are counted over
  all scheduled items. There is no score unless every item was graded.
- **Limits.** Output tokens, total tokens and wall time, including model loading
  and earlier attempts. The total-token limit is checked after each reply, so one
  reply can pass it; that run gets no score.
- **A calm machine.** On macOS a run starts only at normal memory pressure with
  no other local benchmark, and stops at critical pressure.

`rescore` regrades the saved replies twice without a model server: with the
harness, and with the benchmark authors' own code at a pinned commit. EvalScope
carries its own version of the IFBench scorer, so agreement is worth checking.

## Files

`report.json` holds counts, settings, token totals and per-item outcomes without
question or reply text. `private/` (owner-only) holds the native logs, questions,
replies and server log. `run.json` records identity and attempts, and is what
`--resume` checks. EvalScope saves replies at once but publishes grades only when
it finishes, so an interrupted run shows its replies as `ungraded`.

## Limits of this version

- `paired_v1` only: greedy, thinking requested off. The report says what the
  template and replies showed. `none_observed` is not proof that thinking was off.
- EvalScope retries a failed request up to five times. Managed runs record how
  many requests the server answered, so retries are visible.
- The server binary is identified by digest only. It is not matched to a managed
  Runner build.
- No GPU placement evidence beyond the server's own report.
