# Which file feels faster for document chat? (experimental, offline)

Status: **experimental**. This is not a top-level CLI command, not a Runner contract or schema, and has no Hub or upload path. It answers one question from timings you already have: on this machine, which of two exact model files shows the first answer text sooner, for the first question about a document and for a follow-up?

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice SESSION.json          # plain-language result
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice SESSION.json --json   # derived values
```

It reads one local JSON file and prints a result. It never loads a model, measures anything, reads prompts or answers, or contacts a service.

**Exit status:**
- `0`: a result was printed, including "no comparison" and "no verdict".
- `2`: the input was invalid or unreadable, with a specific reason and nothing compared.

## Input: one session (`infergrade.experimental.document_chat_timings.v0`)
The file holds identities, matching conditions and **raw** waits per matched block, never summaries. The synthetic examples in `python/runner-core/tests/fixtures/file_choice/` cover each case below.

| Field | Meaning |
|---|---|
| `format` | exactly `infergrade.experimental.document_chat_timings.v0` |
| `synthetic` | `true` for invented fixture values, `false` for local measurements. It is required, and synthetic output is labelled. |
| `files[]` | 1 or 2 entries: `role` (`A`/`B`); `label` (letters, digits, space and `._+-()`, ≤ 60 characters); `sha256` (64 lowercase hex); `size_bytes`; `status` (`measured`, `deferred` or `failed`); and `reason` when not measured (`memory_pressure`, `load_failed`, `interrupted` or `other`). |
| `files[].conditions` | **Required:** `machine`, `runtime`, `backend`, `workload`, `generation` (short strings, no slashes) and `context_tokens` (integer). **Optional:** `template`, disclosed when it differs. |
| `blocks[]` | Matched blocks numbered 1..n in execution order. `order` is the actual order the measured files ran in that block. |
| `waits[]` | At most one entry per file and step. `step` is `load`, `first_question`, `follow_up` (the document prefix unchanged, reuse allowed) or `follow_up_fresh` (the identical follow-up with nothing reused). Each entry has **either** `first_visible_s` (seconds from request dispatch to the first visible non-whitespace answer text, > 0 and ≤ 3600) **or** `withheld` (`timeout`, `no_visible_text`, `count_mismatch` or `failed`). |

**Rejected inputs (exit 2):**
- unknown fields, so prompts, answers and logs cannot be smuggled in;
- path or markup characters in strings;
- duplicate JSON keys, NaN or Infinity, non-UTF-8 input, more than 1 MiB;
- the same digest twice;
- timings for a file that was not measured;
- blocks out of sequence, and orders that don't list each measured file exactly once;
- invalid waits.

Error messages name the location, never the offending value.

## How it reads a session
- **Per file and step:** the median and range of valid waits, plus counts of withheld waits. A file's values are kept when the other file was deferred, failed or ran under different conditions. `load` is reported separately and never compared.
- **One file:** reused follow-up versus identical fresh follow-up is reported on its own line, separate from the first question.
- **Two files:**
  - the required conditions must match; otherwise there is no comparison and the next action is to match them;
  - a step gets a direction only with **at least 3 matched blocks** where both files have a valid wait, **both orders** (AB and BA) present, and **every** block agreeing on which file was sooner;
  - the stated difference is the median of the per-block differences.
- **Overall:**
  - *sooner for both* when both steps favour one file;
  - *split* when they favour different files, naming each difference;
  - *withheld* when a step with data is inconsistent, has too few blocks or only one order;
  - a step nobody measured is called "not measured".
- **Every result** ends with one next action and "Answer quality unknown".

## Limits
- Reads only what the session file says. It does not verify that the timings were measured, that the digests match files on disk, or that the conditions were what they claim. The output says "Not independently verified".
- One session, one machine. A consistent direction is an observation for these blocks only. No significance testing and no generalisation to other machines, runtimes, documents, context lengths or concurrent use.
- Speed only. It says nothing about answer quality, memory fit or which file to keep.
- No quantization attribution: two files may differ in more than bit width.
