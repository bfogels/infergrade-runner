# Recording a document-chat timing session (experimental, offline, synthetic only)

Status: **experimental**. This is the recording half of [`file_choice`](file_choice.md), which compares models or quants (Model A and Model B). It is not a top-level CLI command, not a Runner contract or schema, and has no Hub or upload path. It runs **only** against a built-in scripted fake, so every session it writes is synthetic and labelled as such. It proves the decisions a real driver needs, not the measurements. The real driver that reuses those decisions against two model files is a separate module: see [file_choice_live.md](file_choice_live.md).

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice_recorder --list
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice_recorder split session.json [--swap]
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice session.json
```

It never loads a model, starts a server or subprocess, measures anything real or contacts a service. Callers choose a built-in scenario name, never a script, server, model file or driver. The output file must not exist yet and is created with mode 0600.

**Exit status:**
- `0`: a session was written, including deferred and withheld results.
- `2`: usage error or refused output file; nothing written.
- `75`: memory pressure before hashing, or after both models had results; nothing written.
- `1`: a failed load after both models had results; nothing written.

## What it decides
- **Schedule:** four blocks in the order AB, BA, BA, AB, so each model runs first twice. Each turn is a fresh load, a first question from an empty slot, then a follow-up with the document unchanged, then an unload.
- **Readiness:** before hashing, before every load and before every request, a machine-state sample goes through the Runner's `speed_bench.assess_readiness`.
  - Warning or critical pressure stops the run, and **nothing more is launched for either model**.
  - Unknown or unmonitored samples are counted in the summary but do not stop it, as in `speed_bench`.
- **Timing:** from request dispatch to the first answer `content` with a visible character. Role events, reasoning, and whitespace, control or format characters (such as a zero-width space) don't count.
- **Withheld instead of a number:**

  | Case | Recorded as |
  |---|---|
  | no completion, or the reply finishes after the 120 s deadline | `failed` |
  | a completion with no visible text | `no_visible_text` |
  | no visible text by the deadline (reading stops there) | `timeout` |
  | reuse counts that don't fit the plan | `count_mismatch` |

  The reuse counts are the server's `prompt_n` and `cache_n`. They must add up to the planned prompt size. A first question must show no reuse. A follow-up must reuse some of the shared document prefix, but no more than all of it.
- **After a stop** (pressure or a failed load):
  - **Both models already had results:** **no session is written** and there is no verdict, because a session cut short could still show one that the full run would not. The summary gives the reason, the blocks completed and one next action: rerun the whole session. The exit status is nonzero and no output file is created.
  - **B stopped before completing its first turn** (always in block 1): A's values stand on their own as `measured`. B is `deferred` (`memory_pressure`) or `failed` (`load_failed`). The reader shows no comparison.
  - **Nothing completed:** if A's first turn didn't complete, both models are `deferred`, or A is `failed` (`load_failed`) and B is `deferred` (`interrupted`), with no blocks.
- **Load versus timing:** a failed load stops the run. A withheld request does not: it is recorded, and the run continues.
- **Fake stand-ins:** Model A and Model B are played by private fake files under a fresh 0700 temporary directory, hashed with `speed_bench.sha256_file` and then deleted. Only the digest and size reach the session. The bytes start with a plain-text "not a model" header and are never GGUF.
- **Output:** the session is checked with `file_choice.validate` before it is written. `"synthetic": true` and the `Synthetic` label prefix are fixed in code, with no flag to change them.

## Scenarios
| Name | What it shows through the reader |
|---|---|
| `split` | A starts 1.0 s sooner; B follows up 0.3 s sooner |
| `sooner_both` | A is sooner for both questions |
| `deferred_b` | pressure before B's first load: A's values stand, B deferred, retry B |
| `runtime_mismatch` | B reports a different runtime build: match the runtime |
| `inconsistent_follow_up` | one block reverses the follow-up: no overall verdict |
| `adverse_streams` | a missing completion, bad reuse counts, no visible text and a timeout are withheld |
| `pressure_late` | pressure in block 3 after both models had results: no session, no verdict, exit 75, no output file |

`--swap` exchanges which synthetic stand-in plays Model A and Model B. Each advantage stays with the same digest. Pressure follows the schedule position, not the model.

## Limits
- **Fake only:** the clock, streams, machine state and files are all scripted. It cannot show that the clock matches what a person sees, that real servers report these counts, or that two real models load in turn under real pressure. This recorder itself can only write synthetic sessions, and there is no flag to change that. Measured sessions come from the separate real driver, documented in [file_choice_live.md](file_choice_live.md).
- **Stopped runs:** a stop after both models have results is reported only in the recorder's summary and exit status, because nothing is written. The completed blocks are not kept for later pooling.
- **Not recorded:** completion time and generation rate after the first text. Load time is reported only, never compared.
