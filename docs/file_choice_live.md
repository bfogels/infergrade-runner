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
- It never stops a process it did not start, and never leaves one it started: every server is stopped after its turn, after a failure, after a refusal, after an interrupt (Ctrl-C) and after SIGTERM or SIGHUP (a SIGHUP the caller already ignores, as under `nohup`, stays ignored). One gap remains: an interrupt or signal in the instant between a server process starting and the driver recording it leaves that server running.
- It never stores or prints a prompt, an answer, a model path or a directory. The session holds labels, digests, sizes, conditions and waits only. One thing from the path does go in: **the default label is the model's file name**, and it is written to the session and printed. Pass `--label-a` and `--label-b` if the file names should not appear.
- It never overwrites a file. The output file must not exist yet, its directory must already exist and be writable, and it is created with mode 0600.
- It never estimates a number. A reply it cannot trust, including one whose reuse is not exactly the planned reuse, is recorded as withheld with a reason.
- It never judges an answer, chooses a model, or uploads anything.

**Exit status:**
- `0`: a session was written, including deferred, failed and withheld results.
- `2`: usage error or refused request. Checked before anything is hashed or started: an output file that exists, an output directory that is missing, not a directory or not writable, a `--context` below 1272 or above the format's maximum, a `--port` outside 1 to 65535, a negative `--gpu-layers`, no `llama-server` found, a `--machine`, `--backend` or label that is not a short plain string, a label that starts with `Synthetic` (in any case), a model file that cannot be read as GGUF, and Model A and Model B being the same file. Checked while hashing and before anything is started: a model file that changes while it is hashed, and both files having the same content. Also `2` when the finished session could not be written. Nothing written.
- `75`: warning or critical memory pressure before hashing, or after both models had results. Nothing written.
- `1`: a failed load after both models had results, or a finished session the reader's own validation would reject. Nothing written.
- `130`: interrupted (Ctrl-C). `128 + N`: stopped by signal N (`143` for SIGTERM, `129` for SIGHUP). In both cases the running server is stopped first, one plain line is printed and nothing is written.

## Schedule and decisions (shared with the scripted recorder)

These are `file_choice_recorder`'s own code paths, documented in [file_choice_recorder.md](file_choice_recorder.md):

- Four blocks in the order AB, BA, BA, AB. Each turn is a fresh server, a first question from an empty slot, a follow-up with the document unchanged, then the server is stopped. A full session is 8 server starts.
- A readiness check (`speed_bench.assess_readiness`) before hashing, before every load and before every request: 25 checks in a full session. Warning or critical memory pressure stops the run and nothing more is launched for either model. Unknown or unmonitored samples are counted in the summary and do not stop it (memory pressure is only monitored on macOS).
- A wait is the time from request dispatch to the first answer `content` with a visible character. The load wait is the time from starting the server process until it has answered and passed every check below; it is reported, never compared.
- Withheld instead of a number: `failed` (no final chunk, an error event, a non-200 reply, a connection that fails or times out, a reply that finishes after the 120 s deadline, or a reply that completes after this run's server process has exited), `no_visible_text`, `timeout` (nothing visible by the deadline), `count_mismatch` (see the prompts below; this driver's rule is stricter than the scripted recorder's). A withheld wait does not stop the run.
- The 120 s deadline is also enforced by the driver itself while it reads a reply: once it has passed, reading stops with no completion, whatever the server is still sending. A server that keeps sending lines without text cannot hold the run open.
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
- Only one server runs at a time. Before starting one, the driver checks that the model file is still the file that was hashed (see below) and that nothing accepts connections on the port; if either check fails, the load fails and nothing is started.
- `-ngl` is recorded in the session's `generation` condition and printed in the summary, together with the pinned sampling settings.

## What is checked about each server, and what is not

Every one of the 8 loads is checked before any request is timed. Any difference is a **failed load** with the reason in the summary:

- **Before the server is started:** the model file's size, modification time and inode are the ones recorded when it was hashed. A file rewritten, replaced or removed since then fails the load with "the model file changed after it was hashed".
- The process this turn started is still running: when it first answers `/health`, again after all the checks below, and again before each reply's final chunk is accepted. An answer on the port after that process exited is not from it and is never recorded.
- `/props` and `/slots` report exactly 1 slot, and its context equals `--context`. A model whose trained context is smaller than `--context` is refused here, because the server then reports the smaller one.
- The file name in the server's `model_path` equals the model file's name. If that path is absolute and exists, it must be the same file on disk. If the server reports a trained context (`/v1/models`), it must equal the one in the file's GGUF header.
- The build the server reports equals the build the first server of the session reported. The session's `conditions.runtime` is that report (`llama-server ` plus the build name), never a label you type. If no server ever reported one, it is `not reported`.
- `/tokenize` returns usable token ids for the built-in word list.

The summary names what was compared with the model file **on every load** (file name, same file on disk, trained context). A comparison that even one server did not allow, for example one that reported a relative path, is not listed.

**Not checked:** the server reports **no digest**. The `sha256` and `size_bytes` in the session are of the file on disk, hashed once before the first load. That the bytes each server loaded are those bytes is not verified. The stat check catches a file that was rewritten or replaced between hashing and a load; it does not catch a change that keeps the size, modification time and inode, or one made after a server opened the file. `--machine` and `--backend` are display labels you declare and are not checked against anything. The offload a server actually achieved for `-ngl` is not read back.

## The prompts

Prompts are lists of token ids, never text, sent to the raw `/completion` endpoint with `n_predict` 32, `ignore_eos` on, `cache_prompt` on, streaming on, `temperature` 0 and `seed` 1.

- The ids come from the server's own `/tokenize` of a built-in list of plain lower-case words (the same list as the [wave recorder](workload_capacity_recorder.md)), so a prompt holds only ordinary word tokens, no control token, and exactly the planned number of them. Tokens are drawn at random from that pool with a fixed seed, so every turn of one model sends the same two prompts. Two models with different tokenizers get different ids of the same sizes, and that is disclosed: each model's `template` condition is `raw token ids pool ` plus the first 8 hex characters of the sha256 of its sorted token pool (`raw token ids pool not read` for both models unless both tokenizers were read, so a session where one model never loaded reports no difference). When the two differ, the reader prints that the template differs between the models (disclosed, not matched) and still compares the waits.
- **Document:** 1196 tokens, shared by both requests of a turn.
- **First question:** the document plus 4 tokens, 1200 in all, sent to a slot that holds nothing.
- **Follow-up:** the same document plus 44 other tokens, 1240 in all.
- **Why the follow-up's first token differs.** After the first question the slot holds the document, the first question's 4 tokens and its reply. The follow-up's first token after the document is chosen to differ from the first question's, so the slot can hold no more than the 1196-token document in common with it, and the reuse the server reports is the document's, not an accident of two random continuations starting alike.
- **Counts are the server's own** (`timings.prompt_n`, `cache_n`, `predicted_n` of the final chunk), copied and never estimated, and they must be **exactly** the planned ones. First question: 1200 processed, 0 reused. Follow-up: 44 processed, 1196 reused. `predicted_n` must be 32. Anything else, including a follow-up that reused only part of the document, one token more than the document, or a final chunk without counts, is `count_mismatch` and no number is recorded. The scripted recorder's rule would accept any follow-up reuse from 1 to 1196; this driver does not, because its prompts are built to share exactly the document.
- **The raw counts are printed, not stored.** The summary has one line per model and step with each distinct processed / reused pair the server reported and in how many blocks, and marks a pair that was withheld together with the planned pair, so a withheld follow-up shows what it actually reused. The session format is the reader's and has no field for counts, so they are not in the file.
- The smallest context that fits is 1240 + 32 = 1272 tokens.

## What a session means, and what it does not

- **Waits only.** It says how long a person waited for the first visible text, with a 1196-token document, on this machine, with these two files. **Answer quality is unknown**: the text is never read, and with random word tokens it means nothing anyway.
- **One machine, one session.** Four blocks on one machine on one day are an observation. They are not a property of the models, and they do not transfer to another machine, backend, context size or build.
- **Synthetic prompts are not a conversation.** Prefill and decode cost per token do not depend on which words are sent, but a real document and real questions have different lengths, and a model may behave differently on real text (stop conditions are disabled here: every reply is exactly 32 tokens).
- **No chat template.** The raw completion endpoint processes the token ids as sent. A chat client applies the model's chat template, which adds tokens around and between the turns and re-renders the conversation for the follow-up; how much of the document a real follow-up reuses depends on that template and client. The session's `template` condition says so by naming a raw token pool instead of a template.
- **Pinned sampling.** Every request is sent with `temperature` 0 and `seed` 1, and the `generation` condition says so (`fixed 32 tokens temperature 0 seed 1 gpu-layers 99`). Sampling can move the first visible text: the wait ends at the first token that shows a visible character, and which tokens come out first (whitespace, an empty piece, or text) depends on what is sampled. Pinning removes that as a difference between blocks; it does not make random-token prompts produce meaningful text, and other sampler settings are the server's defaults.
- **Not independently verified.** The session says what this driver saw. The reader cannot check that timings were measured or that the digests match the served bytes.

## What a real run showed

Measured on 2026-12-17 on a 16 GiB M1 Pro, Metal, Homebrew `llama-server` `b9960-a935fbffe` (not the Runner's pinned llama.cpp revision or managed runtime). Defaults: 4,096 context tokens, 99 offloaded layers, temperature 0, seed 1.

**A small pair completed.** Qwen3.5-0.8B Q4_K_M (Model A, sha256 `fb044e93939a`…, 553 MiB) against Qwen3-0.6B Q8_0 (Model B, sha256 `e150ed544dfe`…, 610 MiB): 8 servers started and stopped, 4 of 4 blocks kept, memory pressure normal at 25 of 25 checks, about 17 s for the session (timed by hand, not recorded). These are two different small models, chosen only because they fit in memory at the time; the pair says nothing about a quant choice.

| Seconds to first visible text, median (min-max) | Model A | Model B |
|---|---|---|
| First question (1,200 tokens, empty slot) | 0.53 (0.52-0.53) | 0.38 (0.38-0.38) |
| Follow-up (1,240 tokens, document unchanged) | withheld in 4 of 4 blocks | 0.03 (0.03-0.03) |
| Load (separate, never compared) | 0.81 (0.76-0.87) | 0.57 (0.54-0.58) |

| Server counts, every block | First question | Follow-up |
|---|---|---|
| Model A | 1,200 processed, 0 reused | 556 processed, **684 reused** |
| Model B | 1,200 processed, 0 reused | 44 processed, 1,196 reused |

- **The exact-reuse rule changed the result.** Model A's server reused 684 of the 1,196 document tokens on every follow-up and processed the rest again. Those four waits are withheld as `count_mismatch`, and the reader gives no follow-up comparison and no overall verdict. An earlier version of this driver accepted any reuse up to the whole document: the same pair then read "Model B responded sooner for both questions", with Model A's follow-up at 0.26 s, a number from a follow-up that did not reuse the whole document. The document was unchanged and 0.26 s is plausibly what a user of that model on that build would wait; it is just not the workload this plan names. The exact-reuse rule measures the planned workload only, so a model or runtime that cannot resume the full prefix gets no follow-up number at all, and the summary then says that repeating the session will not change it.
- Why that server reuses only part of the prefix was not investigated. The qwen35 architecture carries recurrent state, which may limit where a saved prefix can be resumed; that is a guess.
- The two models have different tokenizers, and the reader says so ("template differs between the models"), from the per-model token pool digest.
- One earlier attempt at the same pair stopped in block 3 on a memory-pressure warning after both models had results: exit 75, no session written, as designed.

**Two quants of one model, completed on a later attempt the same day.** Qwen3-4B Q4_K_M (Model A, sha256 `7485fe6f11af`…, 2.33 GiB) against Qwen3-4B Q8_0 (Model B, sha256 `8c2f07f26af9`…, 3.99 GiB), both fetched by the Runner from `Qwen/Qwen3-4B-GGUF` (the session records digests and sizes, not where a file came from), run from this module as merged: 8 servers started and stopped, 4 of 4 blocks kept, all 16 waits valid, memory pressure normal at 25 of 25 checks.

| Seconds to first visible text, median (min-max) | Q4_K_M | Q8_0 |
|---|---|---|
| First question (1,200 tokens, empty slot) | 2.72 (2.72-2.73) | 2.36 (2.36-2.37) |
| Follow-up (1,240 tokens, document unchanged) | 0.16 (0.16-0.17) | 0.14 (0.14-0.14) |
| Load (separate, never compared) | 0.80 (0.72-1.84) | 1.01 (0.82-1.21) |

- Every request reported the planned counts: 1,200 processed and 0 reused, then 44 processed and 1,196 reused, for both files in all four blocks. The two files gave the same token pool digest, so no tokenizer difference is disclosed.
- The reader's result: Q8_0 responded sooner on the first question in 4 of 4 matched blocks, by a median the reader prints as 0.4 s (the per-block differences were 0.35 to 0.37 s); the follow-up difference of 0.018 s is below the display threshold and no direction is shown.
- The larger file being sooner on the first question is what this session measured on this machine and build with 99 layers requested for both files (the offload each server achieved is not read back). It is one session, and it says nothing about another machine, a partial offload, memory headroom or which file answers better.
- **It took seven attempts.** Five attempts deferred on memory pressure before any wait was taken and a sixth after Q4_K_M's first turn (Q8_0 deferred), because other applications were holding several gigabytes. Each time the driver stopped its server and launched nothing more. The run above followed once the owner had freed memory.

**A refusal seen for real.** tinyllama-1.1B (trained context 2,048) asked for 4,096 tokens: the server reported one slot of 2,048, the load was refused, and the other model was never started.

## Limits

- **llama-server only**, started by this driver, one slot, loopback only. A server you already started is not used; if one is listening on the chosen port the load fails.
- **A port is not reserved.** The default port is found free and then released before the server binds it; another program can take it in between. The pre-start check and the per-server checks then fail the load rather than time a stranger.
- **Hard kills.** An interrupt (Ctrl-C), SIGTERM and SIGHUP stop the running server before the driver exits; the command installs handlers for the two signals while it runs and restores the previous ones afterwards. Only SIGKILL or a crash of the interpreter leaves the server it started running, to be stopped by hand. Code that calls `record()` directly instead of the command gets the interrupt behaviour only.
- **A slow trickle of bytes.** The request deadline is checked after every line read. A server that sends less than a line at a time, slowly, is bounded by the socket timeout per read rather than by the deadline.
- **Stopped runs.** A stop after both models have results is reported only in the summary and exit status. The completed blocks are not kept for later pooling.
- **Load time** includes process start, model load and the checks above, as seen by polling `/health` every 50 ms. It is shown separately and never compared.
- **Not recorded:** completion time, generation rate after the first text, memory use, and why a server exited (its output is discarded; rerun the command above by hand to see it).
- **Same settings for both models.** One `--context` and one `--gpu-layers` apply to both and are recorded. A model that cannot take that context is a failed load, not a smaller context. The offload a server actually achieved is still not read back.
- **Speed only.** Nothing about answer quality, memory headroom, or which model or quant to keep.
