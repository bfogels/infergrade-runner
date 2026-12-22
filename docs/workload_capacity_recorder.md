# Recording simultaneous-request waves from a running llama.cpp server (experimental)

Status: **experimental**. This is the recording half of [`workload_capacity`](workload_capacity.md), which reads how many simultaneous requests stayed within limits you set. It is not a top-level CLI command, not a Runner contract or schema, and has no Hub or upload path. It drives a `llama-server` **you already started** on a loopback address and writes one session file that the offline reader accepts unchanged.

```bash
# 1. Start the server yourself, with the slots and context you want to test. Give the model by absolute path.
llama-server -m /abs/path/MODEL.gguf --host 127.0.0.1 --port 8080 -np 4 -c 16384 --cache-ram 0

# 2. Record, then read.
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity_recorder \
    --endpoint http://127.0.0.1:8080 --model-file /abs/path/MODEL.gguf --plan PLAN.json --out SESSION.json
PYTHONPATH=python/runner-core/src python3 -m infergrade.workload_capacity SESSION.json
```

It never starts, stops or configures a server, never chooses or adjusts a limit, and never stores or prints prompt or answer text. The managed Runner path starts servers with one slot; this recorder does not use it. The output file must not exist yet and is created with mode 0600. Its directory must already exist and be writable; that is checked before the model file is hashed or anything is sent, without creating the file.

**Exit status:**
- `0`: a session was written. That includes failed requests and levels the reader will call invalid or unverified.
- `2`: usage error, an endpoint that is not plain-HTTP loopback, an invalid plan, a plan that does not fit this server, a model file that is not GGUF, or a refused output file: one that already exists, one whose directory is missing, not a directory or not writable (refused before anything is sent to the server), or one that could not be written after the session. Nothing written.
- `75`: warning or critical memory pressure before hashing or before a wave. Nothing written.
- `1`: the server could not be reached or gave no usable report, reported a different model or runtime, changed or stopped answering during the session, a slot could not be primed, or the reader would reject the recorded session. Nothing written.

A file exists only after status `0`. There is no partial session: if writing the file fails part-way (for example a full disk), the partial file is removed again, so the same output path can be used for the next attempt. Should that removal itself fail, the message says so.

## The plan file

Everything that shapes the result is declared before measuring and copied verbatim:

```json
{
  "labels": {"machine": "Mac Studio M2 Ultra 64GB", "backend": "metal", "generation": "server default sampling"},
  "limits": {"first_visible_s": 2.0, "quantile": 0.95, "max_failed_requests": 0, "max_dispatch_skew_s": 0.05,
             "completion_s": 30.0},
  "plan": {"waves_per_level": 3, "output_tokens": 128, "series": [
    {"context_tokens": 4096, "cache": "cold", "concurrency": [1, 2, 4, 8]},
    {"context_tokens": 4096, "cache": "reuse", "shared_prefix_tokens": 3584, "concurrency": [1, 2, 4, 8]}]},
  "request_deadline_s": 120
}
```

- `limits` and `plan` are the session format's own fields and are checked by the reader's own validation, before the model file is hashed or the server is contacted. Unknown fields are rejected.
- `labels`: `machine`, `backend` and `generation` are display strings you declare. Optional `model` is the display label (default: the file name). Optional `runtime` is not a label you set: when given, it must equal what the server reports (`llama-server ` plus its build name), or the run is refused.
- `request_deadline_s` (optional, default 120): how long after the wave's intended send time a request may stay open. It is not part of the session format and is not written to the session; keep it with the plan.

## What it does

- **Identity and conditions.** `--model-file` is hashed here (sha256 and size). `server_slots`, `observed_context_per_sequence_tokens` and `runtime` come from the server's own `/props` and `/slots`, never from the plan. A plan whose `context_tokens + output_tokens` exceeds the context one slot reports is refused by the reader's own rule before any request is sent.
- **Exact prompts.** A prompt is a list of token ids, not text. The ids come from the server's own `/tokenize` of a built-in list of plain words, so a prompt holds only ordinary word tokens and exactly `context_tokens` of them. The server's `prompt_n + cache_n` is recorded for every request; the reader marks a level invalid if it is not the planned size.
- **Fixed reply length.** Every request asks for exactly `output_tokens` (`n_predict`) and ignores end-of-sequence. The server's `predicted_n` is recorded; the reader marks a level invalid if it differs. Sampling is the server's default.
- **Waves.** Order: whole rounds, each round running every series in plan order and every level in ascending order, `waves_per_level` rounds. For one wave every connection is opened and every request body is encoded first. All requests are then released together; that instant is second 0 of the wave's clock and its `send_at_s`. Each request records when its bytes had been handed to the socket (`dispatch_at_s`), when the first chunk with visible text arrived (the same rule as the document-chat recorder: roles, whitespace, control and format characters do not count) and when the final chunk arrived. Chunks are stamped as they arrive, before parsing, on one monotonic clock.
- **Counts are copied.** `prompt_processed`, `prompt_reused` and `output_tokens` are the final chunk's `timings.prompt_n`, `cache_n` and `predicted_n`. Nothing is estimated. A reply that ends without all three counts is recorded as `failed`, never as completed.
- **Cold series.** Each request is a new random prompt sent with `cache_prompt` off. Whatever `cache_n` the server reports is recorded; the reader calls a level `cache unverified` if it is not 0.
- **Reuse series.** Before each reuse wave every slot is primed by id with the shared prefix plus one extra token, and must confirm it. Priming is not timed and not part of a wave. Each request of the wave is the shared prefix plus a continuation whose first token differs from the priming token and from every other request of the wave, so no slot can hold more than the prefix in common with it. The reused count the server reports is recorded as it is. A reuse level needs as many distinct word tokens as it has requests; a plan asking for more is refused.
- **Outcomes.** No final chunk by the deadline: `timeout`. A final chunk with no visible text before it: `no_visible_text`. A connection that fails, a non-200 reply, an error event, a line that cannot be parsed (including one nested too deeply), a stream that ends early, a final chunk without counts or any unexpected error while reading one reply: `failed`. The wave still completes and is recorded. These carry `end_at_s` and no counts.
- **Between waves.** The recorder waits until `/slots` shows no slot at work, and before and after every wave it checks that the server still reports the same build, model path, slot count and context.
- **Readiness.** Before hashing and before every wave a machine-state sample goes through `speed_bench.assess_readiness`. Warning or critical pressure stops the run and nothing is written. Unknown or unmonitored samples are counted in the summary and do not stop it (memory pressure is only monitored on macOS).
- **Output.** `"synthetic": false`. The session is run through the reader's `validate` before it is written.

## What is checked about the model, and what is not

The server reports a path and a few header values. It reports **no digest**. So:

- **Checked, refused on a difference:** the file name in the server's `model_path` equals the name of `--model-file`. If that path is absolute and exists on this machine, it must be the same file on disk. If the server reports a trained context (`/v1/models`), it must equal the one in the model file's GGUF header.
- **Not checked:** that the bytes the server loaded are the bytes that were hashed. A server started with a relative path, in another directory, on a different file with the same name and trained context is not detected. A file replaced on disk after the server loaded it is not detected.
- `served_sha256` in every wave is the hash of `--model-file`, written only when the checks above passed. It is not a digest the server computed. The summary names which checks were possible. Start the server with an absolute path to get the same-file check.

## What a real llama-server showed

Checked against one pinned llama.cpp build (`b1-9f102a1`) with a small random-weight model on CPU, 4 slots:

- `/props` gives `total_slots`, `model_path` exactly as it was typed on the server's command line, and `build_info`. `/slots` gives each slot's `n_ctx`. Neither reports a digest, the file size, or whether the KV cache is unified.
- A token-id prompt is processed as sent: nothing is added, and `prompt_n + cache_n` equals the number of ids.
- `cache_prompt` off always reported `cache_n` 0.
- A request whose prompt continues past the shared prefix reused exactly the prefix. The one-token offset exists only when the **whole** prompt is already held: the server then processes the last token again. Timed requests always continue past the prefix, so `shared_prefix_tokens` is declared as sent.
- Above the slot count, requests wait for a slot. A waiting reuse request lands in a slot that holds the prefix plus another request's continuation, and still reused exactly the prefix, because the continuations start with different tokens.
- A request can name its slot (`id_slot`), and the final chunk reports the slot that served it. Priming uses that.
- `n_predict` 0 reports `predicted_n` 1, so priming asks for 1 token.
- The server runs its chat parser over generated text even on `/completion`; text that is not valid UTF-8 (lone byte tokens from a random model) fails there with a 500 "Failed to parse input". With a real model this should not arise; if it does, the request is `failed`.
- **Unified KV cache.** Started without `-np`, this build chose 4 slots and a unified KV cache, and `/slots` then reported the **whole** context for every slot. One request can use it all, but simultaneous requests share it. The plan fit is checked per request only, so a wave whose requests together exceed the shared context is accepted and its requests then fail with the server's "Context size has been exceeded". They are recorded as `failed` and the reader reports a missed limit, which is true of that server setting but is a context limit, not a wait. Start the server with an explicit `-np` and without `--kv-unified` so each slot has its own context, and read the server's log when requests end in an error.
- Two servers can listen on one port. Their reports then alternate, and the recorder stops with "the server's report changed".

## What a real model showed

One session on a 16 GiB M1 Pro, Metal, Homebrew llama.cpp `b9960-a935fbffe` (not the pinned build above), Qwen3-4B Q4_K_M started with `-np 4 -c 16384 -ngl 99 --cache-ram 0`: 4 slots of 4,096 tokens, KV cache not unified. The plan was 2,048-token prompts, 64 output tokens, cold and reuse (1,792 shared) at levels 1, 2, 4 and 8, three waves each, with limits declared beforehand (first visible text within 10 s, completion within 60 s, no failures).

- 24 waves, 90 requests, all completed. Every `prompt_n + cache_n` and `predicted_n` equalled the plan, every cold request reported `cache_n` 0 and every reuse request reported exactly 1,792. No reply ended early. The recording took 6.6 minutes.
- The reader placed the cold boundary between 2 and 4 simultaneous requests (slowest first visible text 9.66 s at level 2, 19.48 s at level 4) and found no boundary for reuse up to 8 (9.22 s at level 8). One session on one machine: an observation, not a capacity.
- **The server's host prompt cache.** A first attempt against the same server without `--cache-ram 0` stopped before wave 5 with status 75. The server's memory footprint had reached 5.7 GB, against 2.4 GB for the whole session once the option was set. llama-server keeps finished prompts in host memory by default (`--cache-ram`, 8192 MiB in this build), and cold waves send a new prompt every time. That is the likely cause; the server's log was not verbose enough to confirm it, and the only evidence is the footprint with and without the option. Start the server with `--cache-ram 0` for a recording, and note that the timings then describe a server without that cache.

The random-weight run proves the recorder's mechanics only. Its timings come from a random-weight model on a shared CPU and are **not evidence of anything**. They must never be presented as a capacity.

## Limits

- **llama-server only**, over plain HTTP on a loopback address. `http.client` connections are direct and do not consult proxy settings. Any other host is refused before a socket is opened. `localhost` is resolved once at the start, every address it gives must be loopback, and every connection of the run goes to those addresses; the name is not resolved again.
- **Not independently verified.** The session says what this recorder saw. The reader cannot check that timings were measured, that the digest matches the served bytes, or that limits were chosen before measuring.
- **Client view.** Times are when chunks reached this process. Python threads stamp them; with many requests, thread scheduling adds delay that counts against the waits and the dispatch skew, as the reader intends.
- **Stopped runs write nothing.** Pressure, a server that stops answering, or a changed report end the run with no file, because requests that failed with a dying server would read as a missed limit. A server that dies because of the load is not told apart from one that was stopped. Completed waves are not kept.
- **One server setting per session.** A result holds for the recorded slot count and context only. To compare `-np` values, restart the server and record another session.
- **Synthetic prompts.** Random word tokens are not a conversation. Prefill and decode cost per token do not depend on the words, but the answers mean nothing, and a model may behave differently on real text (for example stop conditions, which are disabled here).
- **Speed only.** Nothing about answer quality, memory headroom, or which model or quant to keep.
