# Recording a document-chat timing session from two model files (experimental)

Status: **experimental**. This is the real driver for [`file_choice_recorder`](file_choice_recorder.md), and the measuring half of [`file_choice`](file_choice.md), which compares two models or quants (Model A and Model B). It is not a top-level CLI command, not a Runner contract or schema, and has no Hub or upload path. It starts a `llama-server` on a loopback port for one model file at a time, times how long the first visible answer text takes for a first question and a follow-up, and writes one session file that the offline reader accepts unchanged.

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice_live \
    --model-a /abs/path/A.gguf --model-b /abs/path/B.gguf \
    --machine "MacBook Pro M1 Pro 16GB" --backend metal --out SESSION.json
PYTHONPATH=python/runner-core/src python3 -m infergrade.file_choice SESSION.json
```

Options: `--context N` (context tokens for the one slot, default 4096, at least 1272), `--gpu-layers N` (the same for both models, default 99), `--server-path PATH` (default: `llama-server` found on `PATH`), `--port N` (1 to 65535, default: a free loopback port), `--label-a` and `--label-b` (display labels, default: each file's name).

**What it does:** it reuses the scripted recorder's schedule and decisions unchanged and supplies the three things the scripted fake stood in for: starting and stopping a server per turn, checking what that server reports, and sending exact prompts.

**What it never does:**
- It never listens on, or connects to, anything but `127.0.0.1`. Connections are direct and do not consult proxy settings.
- It never stops a process it did not start, and never leaves one it started: every server is stopped after its turn, after a failure, after a refusal and after an interrupt (Ctrl-C).
- It never stores or prints a prompt, an answer, a model path or a directory. The session holds labels, digests, sizes, conditions and waits only.
- It never overwrites a file. The output file must not exist yet, its directory must already exist and be writable, and it is created with mode 0600.
- It never estimates a number. A reply it cannot trust is recorded as withheld with a reason.
- It never judges an answer, chooses a model, or uploads anything.

**Exit status:**
- `0`: a session was written, including deferred, failed and withheld results.
- `2`: usage error or refused request. Checked before anything is hashed or started: an output file that exists, an output directory that is missing, not a directory or not writable, a `--context` below 1272 or above the format's maximum, a `--port` outside 1 to 65535, a negative `--gpu-layers`, no `llama-server` found, a `--machine`, `--backend` or label that is not a short plain string, a label that starts with `Synthetic` (in any case), a model file that cannot be read as GGUF, and Model A and Model B being the same file. Checked after hashing and before anything is started: both files having the same content. Also `2` when the finished session could not be written. Nothing written.
- `75`: warning or critical memory pressure before hashing, or after both models had results. Nothing written.
- `1`: a failed load after both models had results. Nothing written.

## Schedule and decisions (shared with the scripted recorder)

These are `file_choice_recorder`'s own code paths, documented in [file_choice_recorder.md](file_choice_recorder.md):

- Four blocks in the order AB, BA, BA, AB. Each turn is a fresh server, a first question from an empty slot, a follow-up with the document unchanged, then the server is stopped. A full session is 8 server starts.
- A readiness check (`speed_bench.assess_readiness`) before hashing, before every load and before every request: 25 checks in a full session. Warning or critical memory pressure stops the run and nothing more is launched for either model. Unknown or unmonitored samples are counted in the summary and do not stop it (memory pressure is only monitored on macOS).
- A wait is the time from request dispatch to the first answer `content` with a visible character. The load wait is the time from starting the server process until it has answered and passed every check below; it is reported, never compared.
- Withheld instead of a number: `failed` (no final chunk, an error event, a non-200 reply, a connection that fails or times out, or a reply that finishes after the 120 s deadline), `no_visible_text`, `timeout` (nothing visible by the deadline), `count_mismatch` (see the prompts below). A withheld wait does not stop the run.
- A failed load stops the run. So does memory pressure. If both models already had results, **no session is written**, because a session cut short could still show a verdict the full run would not. If B stops before completing its first turn, A stands alone as `measured` and B is `deferred` or `failed`. If A's first load fails, A is `failed`, B is `deferred` (`interrupted`) and the session has no blocks.

The scripted recorder's `Recorder` still writes only synthetic sessions. This module's `MeasuredRecorder` subclass is the one place that writes `"synthetic": false` and labels without the `Synthetic` prefix, and it exists only for this driver. The finished session is run through `file_choice.validate` again before it is written.

## How each server is started

```
llama-server -m <absolute model path> --host 127.0.0.1 --port <port> -np 1 -c <context> -ngl <gpu layers> --cache-ram 0 --slots
```

- One slot (`-np 1`), so the context asked for is the context that slot has.
- `--cache-ram 0` turns off the server's host prompt cache, so the only reuse is what the one slot still holds from the first question. The timings describe a server without that cache.
- The environment is the caller's without any variable whose name starts with `LLAMA_` or `GGML_` (in any case). Those can change offload, device, threads or context without appearing on the command line, and so could differ between the two models unrecorded.
- The server's own output is discarded. Standard input is closed.
- Only one server runs at a time. Before starting one, the driver checks that nothing accepts connections on the port; if something does, the load fails and nothing is started.

## What is checked about each server, and what is not

Every one of the 8 servers is checked after it answers `/health` and before any request is timed. Any difference is a **failed load** with the reason in the summary:

- The process this turn started is still running. An answer on the port after that process exited is not from it.
- `/props` and `/slots` report exactly 1 slot, and its context equals `--context`. A model whose trained context is smaller than `--context` is refused here, because the server then reports the smaller one.
- The file name in the server's `model_path` equals the model file's name. If that path is absolute and exists, it must be the same file on disk. If the server reports a trained context (`/v1/models`), it must equal the one in the file's GGUF header.
- The build the server reports equals the build the first server of the session reported. The session's `conditions.runtime` is that report (`llama-server ` plus the build name), never a label you type. If no server ever reported one, it is `not reported`.
- `/tokenize` returns usable token ids for the built-in word list.

**Not checked:** the server reports **no digest**. The `sha256` and `size_bytes` in the session are of the file on disk, hashed once before the first load. That the bytes each server loaded are those bytes is not verified; a file replaced on disk during the session is not detected. `--machine` and `--backend` are display labels you declare and are not checked against anything. The offload a server actually achieved for `-ngl` is not read back.

## The prompts

Prompts are lists of token ids, never text, sent to the raw `/completion` endpoint with `n_predict` 32, `ignore_eos` on, `cache_prompt` on and streaming on.

- The ids come from the server's own `/tokenize` of a built-in list of plain lower-case words (the same list as the [wave recorder](workload_capacity_recorder.md)), so a prompt holds only ordinary word tokens, no control token, and exactly the planned number of them. Tokens are drawn at random from that pool with a fixed seed, so every turn of one model sends the same two prompts. Two models with different tokenizers get different ids of the same sizes.
- **Document:** 1196 tokens, shared by both requests of a turn.
- **First question:** the document plus 4 tokens, 1200 in all, sent to a slot that holds nothing.
- **Follow-up:** the same document plus 44 other tokens, 1240 in all.
- **Why the follow-up's first token differs.** After the first question the slot holds the document, the first question's 4 tokens and its reply. The follow-up's first token after the document is chosen to differ from the first question's, so the slot can hold no more than the 1196-token document in common with it, and the reuse the server reports is the document's, not an accident of two random continuations starting alike.
- **Counts are the server's own** (`timings.prompt_n`, `cache_n`, `predicted_n` of the final chunk), copied and never estimated. `prompt_n + cache_n` must equal the planned size. A first question must report no reuse. A follow-up must report some reuse and at most 1196. `predicted_n` must be 32. Anything else, including a final chunk without counts, is `count_mismatch`.
- The smallest context that fits is 1240 + 32 = 1272 tokens.

## What a session means, and what it does not

- **Waits only.** It says how long a person waited for the first visible text, with a 1196-token document, on this machine, with these two files. **Answer quality is unknown**: the text is never read, and with random word tokens it means nothing anyway.
- **One machine, one session.** Four blocks on one machine on one day are an observation. They are not a property of the models, and they do not transfer to another machine, backend, context size or build.
- **Synthetic prompts are not a conversation.** Prefill and decode cost per token do not depend on which words are sent, but a real document and real questions have different lengths, and a model may behave differently on real text (stop conditions are disabled here: every reply is exactly 32 tokens).
- **No chat template.** The raw completion endpoint processes the token ids as sent. A chat client applies the model's chat template, which adds tokens around and between the turns and re-renders the conversation for the follow-up; how much of the document a real follow-up reuses depends on that template and client. The session's `template` condition says `none (token ids on completion endpoint)`.
- **Server default sampling.** Sampling affects which tokens come out, not when the first one does, but it is not pinned.
- **Not independently verified.** The session says what this driver saw. The reader cannot check that timings were measured or that the digests match the served bytes.

## What a real run showed

Measured on 2026-12-17 on a 16 GiB M1 Pro, Metal, Homebrew `llama-server` `b9960-a935fbffe` (not the Runner's pinned llama.cpp revision or managed runtime). Defaults: 4,096 context tokens, 99 offloaded layers.

**A small pair completed.** Qwen3.5-0.8B Q4_K_M (Model A, sha256 `fb044e93939a`…, 553 MiB) against Qwen3-0.6B Q8_0 (Model B, sha256 `e150ed544dfe`…, 610 MiB): 8 servers started and stopped, 4 of 4 blocks kept, all 16 waits valid, memory pressure normal at 25 of 25 checks, about 17 s for the whole session. The same pair was recorded twice (before and after the fixes that came with this driver's tests) with the same direction and nearly the same numbers.

| Seconds to first visible text, median (min-max) | Model A | Model B |
|---|---|---|
| First question (1,200 tokens, empty slot) | 0.53 (0.53-0.53) | 0.38 (0.38-0.38) |
| Follow-up (1,240 tokens, document unchanged) | 0.26 (0.26-0.26) | 0.03 (0.03-0.03) |
| Load (separate, never compared) | 0.81 (0.78-0.91) | 0.55 (0.52-0.57) |

These are two different small models, chosen only because they fit in memory at the time; the pair says nothing about a quant choice. One thing in it is worth a follow-up: Model A's follow-up took about half its first question while Model B's took under a tenth. Both reported a reuse count the plan accepts, which is any reuse up to the whole document, so the session does not show how much of the document each one reused. The qwen35 architecture carries recurrent state, which may limit how much of a prefix it can reuse. That is a guess, not a finding.

**The pair this was built for did not run.** Qwen3-4B Q4_K_M against Q8_0 was attempted three times that day. Each time the driver loaded the first model, read memory pressure as "warning" before the first question, stopped that server, launched nothing more and wrote a session with both models `deferred (memory_pressure)` and no waits. Other applications on the machine were holding several gigabytes. That is the readiness rule working as intended, and it means there is still no real two-file comparison of two quants.

**A refusal seen for real.** tinyllama-1.1B (trained context 2,048) asked for 4,096 tokens: the server reported one slot of 2,048, the load was refused with "the server reports 1 slot(s) of 2048 tokens, not 1 of 4096", and the other model was never started.

## Limits

- **llama-server only**, started by this driver, one slot, loopback only. A server you already started is not used; if one is listening on the chosen port the load fails.
- **A port is not reserved.** The default port is found free and then released before the server binds it; another program can take it in between. The pre-start check and the per-server checks then fail the load rather than time a stranger.
- **Hard kills.** An interrupt (Ctrl-C) stops the running server before the driver exits. If the driver itself is killed outright (SIGKILL, a crash of the interpreter), the server it started is left running and must be stopped by hand.
- **Stopped runs.** A stop after both models have results is reported only in the summary and exit status. The completed blocks are not kept for later pooling.
- **Load time** includes process start, model load and the checks above, as seen by polling `/health` every 50 ms. It is shown separately and never compared.
- **Not recorded:** completion time, generation rate after the first text, memory use, and why a server exited (its output is discarded; rerun the command above by hand to see it).
- **Same settings for both models.** One `--context` and one `--gpu-layers` apply to both. A model that cannot take that context is a failed load, not a smaller context.
- **Speed only.** Nothing about answer quality, memory headroom, or which model or quant to keep.
