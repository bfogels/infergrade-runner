# Private session recording

This module is experimental and off by default. It has no CLI switch, automatic
collection or connection to a production run. The tests use the standard
library HTTP serializer, Runner's llama.cpp chat and native completion
adapters, and the JSON client used for template checks with an in-memory
transport. They never open a listener.

`test_session_recording_adapter` compares the request and complete adapter
result with capture off, with capture on and after reading the saved chunks
on a synthetic clock. Its in-process replay helper handles one successful
event stream for the fixture request. It checks the serialized method, path
and body before returning any bytes. Failed exchanges cannot supply a
successful answer. A native completion that reads through EOF includes the
wait for the connection to close. A chat parser that stops at `[DONE]` does
not incur that wait.

The tests also check a parser that stops at `[DONE]` before
the last read. Even if the parser succeeded, the independent byte count
reveals that the recording is incomplete. This checks a simulated exchange.
It does not establish real transport coverage or reproduce a benchmark run.

## Observation boundary

The caller explicitly constructs `infergrade.session_recording.Recorder` with a
private directory outside any repository, run directory and evidence archive.
Only use synthetic fixtures or approved local benchmark content known to be
free of secrets. Original request and response bodies can contain private text.
Never send a recording to the Hub or add it to a result bundle.

Supply a copy of each observation to `observe`. The recorder never opens the
transport, changes a request, consumes a response or calls a scorer. Its clock
starts with the first observed event. Its timestamps measure when the caller
made the observation. They cannot establish the speed of a deployment.

1. `start` identifies the engine and build digest. Readiness probes can follow.
2. `ready` records the effective model, slots and context per slot. Include the
   digest of the full effective configuration when available. `sample` records
   one resource observation with its unit in the field name.
3. `request` takes a zero-based ID in dispatch order, method, allowlisted path
   and exact body bytes. Record an empty body explicitly. Exchanges can interleave.
   Keep the native `/completion` and `/apply-template` paths verbatim.
   A template check can contain the complete rendered prompt.
4. `response` records the HTTP status and media type. Each `chunk` takes bytes
   as observed, including any partial UTF-8 characters or partial stream events.
   Thinking, tool calls, visible content and token usage stay in their original
   protocol fields. Absent fields stay absent.
5. `end` includes the independently counted response bytes and the observed
   outcome. A recorded drop or cancellation is a complete observation of a
   failed exchange. A missing end event makes the capture incomplete.
6. Once the client has finished, call `close(expected_requests=...)` with the
   number dispatched from the caller's own accounting, including probes and
   retries. Do not infer this number from the recording.

## Limits and failure handling

The store reserves at most 16 sessions of at most 16 MiB and 65,536 events each.
A new capture fails when the directory is full. Nothing is evicted. A reservation
starts as an interrupted marker. Only the final atomic replacement can clear that
marker. An interrupted write can leave a private `.partial` file containing
valid JSON. Both readers refuse this file. Use the final path returned by
the recorder.

Headers, query parameters and arbitrary metadata are outside the format. A
credential check scans bodies after joining chunks and inspects each choice
and tool stream separately. It checks for SSE data fields in the bytes even
if the server labels a stream as JSON, and inspects JSON errors even if a
stream was promised. The original media type and bytes stay untouched.

A chat tool call can carry JSON inside a string named `arguments`. The
recorder joins the fragments for each call before inspecting escapes in
that additional JSON layer. Incomplete or duplicate fields in an escaped
argument invalidate the recording. The check stops at that layer.

A drop mid-UTF-8 character or an incomplete JSON data field invalidates the
recording and leaves no bodies. In a stream the recorder decodes JSON escapes
only inside data fields. Any backslash elsewhere, even in a comment or
trailing error, also invalidates the recording. Plain text and incomplete
non-streaming JSON must pass the raw credential check and contain no backslashes, even at EOF.
This is a backstop for controlled input. It cannot identify arbitrary secrets in free text. An unknown
event, suspected credential, ordering error, missing observation or exceeded
limit leaves a reason in `missing` and no bodies in the final record. Store
errors must stay with the observer and must never trigger a request retry.

The schema is `schemas/json/session_recording.schema.json`. The only evidence
classes permitted are `simulated` and `replayed`. Neither is publishable.
Empty `missing` means the recorded observations passed the format checks. A
capture point still has to demonstrate it saw every actual exchange. A new real capture and full report reproduction remain separate gates.

## Checking a recording privately

Use `session_recording.load_complete(path, expected_requests=...)` with the
independently recorded dispatch count. This returns private bytes encoded as
base64 after checking structure, order, completeness and sensitive content.
Keep them local.

For a content-free review, `session_recording.digest_view` takes the same inputs.
It returns only the evidence class, a false publication flag and whole-body
SHA-256 digests with outcomes in dispatch order. A missing response has no hash.
An empty response has the digest of zero bytes. It emits no text, per-token
digests, paths, headers, timings or machine identifiers. Matching digests reveal
equality and can confirm guesses about short messages. Treat this as private
unless redistribution is approved. Neither function sends or writes anything.

## Reconstructing an earlier report

For a closed managed pilot directory, call `session_history.reproduce(folder)`.
It reads a single local run. Use it only with trusted historical folders. It
returns counts of matched rows and groups plus an inventory of unavailable
observations. Its result is always marked replayed and cannot be published.

For IFBench, MMLU-Pro and BBEH, the check uses the pinned panel, saved native
logs, existing ingestion code and summary calculation. It compares the exact
items, summary, generation and token totals, and the regrade's identity and
report digests where available. Python versions can round the last bit of a
Wilson interval differently. Only these endpoints allow an absolute difference
of up to `sys.float_info.epsilon` (about 2.22 × 10⁻¹⁶). Counts, rates, times,
items and the regrade's report digest still require an exact match.
The reader also checks the managed server observations and recorded launch
against the requested settings. It checks that each attempt's recorded generation
count selects a span of the server log with the matching token total. It also
checks the individual reply lengths regardless of panel order. This cannot
establish which reply belonged to which request. The original regrade is never run again.

For the closed single-round document chat pilots, both AIPerf exports must
match the planned conversation ID and turn. The two exports must agree
on a request ID that is unique across all load levels. When the client
summary includes phases, it must identify one profiling phase. Any recorded
concurrency and session count must match that level's plan. Older summaries
without phases can still be checked but cannot confirm those settings.

The check compares the entire exported payload with the stored plan and
checks the plan's model, streaming options and generation settings against
Runner's request. It then rebuilds the request rows, level summaries,
breakdown by kind and prefix reuse. When recorded, the prompt length warning
count and round breakdown must also agree. An unknown count cannot show
that no prompts were shortened. Older reports can omit both fields.
A stop reason, server failure or client error contradicts a completed run.
Client packets include timing after packet parsing. They cannot
reproduce network chunk boundaries or prove a real-time speed measurement.

These are internal consistency checks. They provide no independent evidence
of machine state, authenticity or the absence of unrecorded attempts.
