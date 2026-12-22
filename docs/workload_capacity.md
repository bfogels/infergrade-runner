# How many simultaneous requests stayed responsive? (experimental, offline)

Status: **experimental**. Not a top-level CLI command, not a Runner contract or schema, and no Hub or upload path. It answers one question from timings you already have: on this machine, for one exact model file, at a given prompt size and cache condition, up to which **tested** number of simultaneous requests did every request stay within the limits you set?

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity SESSION.json          # plain-language result
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity SESSION.json --json   # derived values
```

It reads one local session file (JSON) and prints a result. It never loads a model, starts a server, measures anything, reads prompts or answers, or contacts a service.

**Exit status:**
- `0`: a result was printed, including failing and unresolved levels.
- `2`: the input was invalid or unreadable, with a specific reason and nothing read.

Sessions come from the synthetic controls below or from [`workload_capacity_recorder`](workload_capacity_recorder.md), which drives a llama.cpp server you already started on a loopback address and writes this format. This reader stays offline either way.

## What it reports, and what it never claims

For each planned **series** (one prompt size × one cache condition), and for each tested **level** (number of requests dispatched together):

- requests in flight: the peak number open at once in each wave, from sending a request until the client saw it end, replayed from the recorded timestamps (lowest and highest across waves). Configured concurrency is not used for this;
- requests receiving: the peak number of completed requests between their first visible text and their end at one instant, also replayed from the timestamps;
- waves run versus planned; failed requests by kind (`timed out`, `showed no visible text`, `ended in an error`) out of all requests;
- time to first visible text per request: median, the declared tail quantile and max, measured from the wave's **intended send time**. Client lag and queueing count against it. When a level has too few requests for the tail quantile to differ from the slowest request, the table shows `=max` and the reason names the slowest request;
- time to complete per request (median, max), also from the intended send time;
- wave output tok/s: completed output tokens divided by the wave's wall-clock span (intended send to last end), median and range across waves;
- reused prompt tokens per request (lowest and highest), as the runtime reported them, in the text table and JSON; in JSON also the largest dispatch skew;
- a status: `met limits`, `missed limits`, `too few waves`, `invalid`, `cache unverified` or `not run`.

Then one result per series:

| Verdict | Meaning |
|---|---|
| `no_limit_in_range` | Every tested level met the limits. The top tested level is **not a maximum**: "No boundary was found; nothing above *n* was tested." |
| `limit_bracketed` | Levels met the limits up to *h*; the next tested level *f* missed them. "In these tests the boundary is between *h* and *f*." Untested levels in between are named as untested; no value between them is inferred. |
| `no_level_passed` | The lowest tested level missed the limits. |
| `unresolved` | The levels met the limits up to *h* (or none), then a level was invalid, cache-unverified, short of planned waves or not run. That is **not a limit**; nothing above it is summarized. |
| `inconsistent` | A lower level missed the limits while a higher one met them. No highest passing level is stated. |

In flight and receiving are the **client's view**, not the server's slot use. A request in flight may still be waiting for a slot, and the client sees text and ends only after the server sent them. The reader never infers which requests held a slot, and it does not assume a slot is held until the client sees a request end.

Each result names its series, for example "Highest tested level that met the limits with cold 4096-token prompts: 2 simultaneous requests. The next tested level, 4, missed them: slowest of 12 requests: time to first visible text 2.16 s against a 2.00 s limit." When requests that failed early left fewer in flight at once than were sent, a passing level is named with the achieved number and the failure count, for example "4 requests sent together, with as few as 2 in flight at once after early failures (2 of 12 requests failed)", not "4 simultaneous requests". It never extrapolates between or beyond tested levels or across prompt sizes. It never states a capacity, a number of supported users or a hardware fit, and it never compares model files. Cold and reuse series are never pooled. Every output ends with "Answer quality unknown".

When `synthetic` is true, the header says SYNTHETIC FIXTURE, every series heading ends with `[synthetic]`, and every result statement starts with "Synthetic accounting check, not a measurement" in both text and JSON, so a statement quoted alone still says what it is.

## Input: one session (`infergrade.experimental.concurrent_waves.v0`)

The file holds identities, declared limits, the plan and **raw** per-request timestamps, never summaries or text. Unknown fields are rejected everywhere, so prompts, answers and logs cannot be smuggled in.

| Field | Meaning |
|---|---|
| `format` | exactly `infergrade.experimental.concurrent_waves.v0` |
| `synthetic` | `true` for invented values, `false` for local measurements. Required; synthetic output is labelled. |
| `model` | `label` (display only, never parsed), `sha256` (64 lowercase hex), `size_bytes` |
| `conditions` | `machine`, `runtime`, `backend`, `generation` (short strings, no paths), `server_slots` (declared server parallelism, integer) and `observed_context_per_sequence_tokens`: the context one request can actually use, as observed from the running server. Use the Runner placement receipt's field of the same name, parsed from server logs, not the requested `-c`. In llama.cpp builds without a unified KV cache, parallel slots divide the context. With a unified KV cache every slot reports the whole context and simultaneous requests share it, so the per-request fit check does not cover a wave. Optional `template`. |
| `limits` | **Required and explicit:** `first_visible_s` (limit in seconds), `quantile` (0.5–1; 1 means every request), `max_failed_requests` per level, `max_dispatch_skew_s` (how long after the intended send time every request must actually have been sent, at most 10 s). Optional `completion_s` (time-to-complete limit at the same quantile). |
| `plan` | `waves_per_level` (3–20), `output_tokens` (fixed reply length every request must generate) and `series[]`: `context_tokens` (prompt tokens per request), `cache` (`cold` or `reuse`), `concurrency` (strictly increasing levels, 1–256) and, for reuse only, `shared_prefix_tokens` (tokens each request may reuse, less than `context_tokens`). |
| `waves[]` | Numbered 1..n in execution order. Each names its planned `context_tokens`, `cache` and `concurrency`, the `served_sha256` and `runtime` actually serving it, `send_at_s` (the one instant all its requests were meant to be sent: an open-loop burst, not one request after another) and its `requests[]`. In sessions written by [`workload_capacity_recorder`](workload_capacity_recorder.md), `served_sha256` is the hash of its `--model-file` copied into every wave, not a digest the server computed, so for those sessions the reader's identity-mismatch check proves nothing about the bytes that were served. |
| `requests[]` | Numbered 1..n in dispatch order. Times are seconds on the wave's own monotonic clock. `dispatch_at_s`; `outcome` (`completed`, `timeout`, `no_visible_text` or `failed`). A completed request has `first_visible_at_s` (first visible non-whitespace answer text; roles, reasoning and empty chunks do not count), `done_at_s`, and the runtime's own counts `prompt_processed`, `prompt_reused` and `output_tokens`. Any other outcome has `end_at_s` (when the client saw it end) and no counts. |

For example, llama.cpp's server reports `prompt_n`, `cache_n` and `predicted_n` in its final `timings`. The recorder copies those counts and never estimates them.

**Rejected inputs (exit 2):** unknown fields; path or markup characters in strings; duplicate keys, NaN/Infinity, non-UTF-8, more than 8 MiB; fewer than 3 planned waves per level; a series whose `context_tokens + output_tokens` exceeds `observed_context_per_sequence_tokens` (those requests cannot fit one slot); unplanned series or levels; waves or requests out of sequence; dispatch times that go backwards or fall before the wave's `send_at_s`; a completed request without `dispatch_at_s < first_visible_at_s <= done_at_s` or without its counts; counts on a request that did not complete; a reuse series without a valid shared prefix. Error messages name the location, never the offending value.

## How a level is read

A wave that does not measure what it declares makes the whole level **invalid**:
- **request count:** it recorded a different number of requests than its level;
- **identity:** `served_sha256` or `runtime` differs from the session's model and runtime;
- **dispatch skew:** a request was sent more than `max_dispatch_skew_s` after `send_at_s`. The client fell behind, so the wave was not the burst it claims to be;
- **no overlap:** a completed request finished at or before the wave's last dispatch. The timestamps then show the requests were not all in flight together. A request that *failed* early (for example an instant rejection) is a failure, not missing overlap;
- **request mismatch:** a completed request's `prompt_processed + prompt_reused` is not the series' `context_tokens`, or its `output_tokens` is not the plan's;
- **slot contradiction:** more completed requests were receiving output at one instant than the declared `server_slots`. Either the server ran more requests at once than declared, so its per-sequence context may differ too, or output reached the client in late bursts. The timestamps cannot tell which, so the level is withheld rather than read as a pass or a fail. A constant delivery delay shifts every request alike and does not change this count. A recorder should stamp each chunk as it arrives.

A level with **more waves than planned** is also invalid. Extra waves, for example after a retry, are never dropped and never chosen between.

The cache condition must be confirmed by the runtime's counts for every completed request. For `cold` that means nothing reused. For `reuse` that means exactly the whole `shared_prefix_tokens`. Partial, one-token or varied reuse is a different workload: it leaves more prompt to process, so a level that mixes it with full reuse would pool different workloads and could place a false boundary. This is stricter than the document-chat recorder's follow-up rule (part of the prefix). If the pinned runtime reports a fixed offset, for example re-processing the last shared token, the recorder must declare the prefix it actually reuses; the reader does not guess. Otherwise the level is **cache unverified**: no pass and no fail, with the reused counts in the table and JSON.

The precedence is invalid, then cache unverified, then:
1. **Failures:** more failed requests than `max_failed_requests` misses the limits, even if waves are still missing. More waves can never remove a failure.
2. **Coverage:** fewer waves than planned is **too few waves** (unresolved). A truncated level is never read as passing.
3. **Tail:** the declared quantile is a **nearest rank over every request at the level**, with waits measured from the intended send time. Failed requests count as slower than any wait, so failures can never be averaged away. With fewer than `1/(1-q)` requests (20 for 0.95), the quantile is the slowest request. The output then reports the slowest request, not a percentile. A value equal to the limit meets it; times are compared as the exact decimals recorded. Limits print as declared, and a value over its limit prints with as many decimals as it takes to differ from it, so a miss never reads as equal to the limit.

Medians and maxima are over completed requests and always sit beside the failure count.

## Synthetic controls

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity_controls --list
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity_controls --check
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity_controls boundary OUT.json
```

The controls are built from an invented, deterministic stand-in server: 4 slots, shared prefill and per-slot decode slowing as more requests run. Requests beyond the slots wait for the running group, and an optional queue rejects excess requests at once. None of these numbers describe a real model or machine. Each control has a known expected reading. `--check` reads every control through the same strict path as a session file and exits 1 if any reads differently. Every line it prints is marked as a synthetic accounting check.

- **Positive:** `boundary` gives a different bracket for cold 4096 (2–4), reuse 4096 (4–8) and cold 1024 (no limit up to 4). `no_limit` meets the limits at every tested level. `serial_only` tests one request at a time.
- **Negative:** `serialized` (sent one after another, so never in flight together), `late_send` (last request 60 ms after the intended send time, 50 ms allowed), `other_model` (a wave served a different file), `unconfirmed_reuse` (reuse declared, none counted), `partial_reuse` (one request per wave at level 4 reused 1 token, not the whole prefix; counts only), `oversubscribed` (4 slots declared, 8 requests receiving at once at level 8), `hidden_timeout` (one timeout under good medians), `inconsistent`, `truncated`, `extra_wave` and `rejected` (instant rejections still fail).

Every control session says `"synthetic": true`. There is no option to change that and no way to point the controls at a server, endpoint, process or model file. The output file is created new (mode 0600) and never overwritten.

## Scope and limits

- **Simultaneous, identical requests only.** A level stands for that many people waiting at the same moment with the same prompt size and reply length. Real users arrive at different times, with different histories and reply lengths. Arrival patterns, mixed prompt sizes and long-running sessions are not represented.
- **Serial and agent claims.** One request at a time (level 1) says nothing about simultaneous users, and single-user speed measurements (`infergrade bench`, document-chat waits) cannot answer this question in either direction. An agent calling the model step by step is one serial user. Several agents at once are simultaneous users with different histories and growing contexts. This format does not represent them, and no agent claim follows from it.
- **Reuse and context are per slot.** A reuse series measures requests whose slots already held the shared prefix. The priming requests are not part of a wave and are not timed. A result holds only at the recorded `server_slots` and observed per-sequence context. The reader checks the declared slots only against the receiving count above. It cannot see a server that ran fewer requests at once than declared. Changing the slot count changes both, so a result never carries over to another server setting. If a server truncates or rejects a prompt anyway, that shows up as a failure or a request mismatch, never as a pass.
- **One session, one machine, one model file.** Not independently verified: the reader does not check that timings were measured, that digests match files, or that limits were chosen before measuring. It cannot detect limits edited after the fact.
- **No memory or readiness reading.** Memory headroom and machine readiness are separate Runner work. The recorder defers, and writes nothing, when readiness says so.
- **Speed only.** Nothing about answer quality or which model or quant to keep. No new score, rank or recommendation.
