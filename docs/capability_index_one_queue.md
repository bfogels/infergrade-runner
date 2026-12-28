# One queue for the capability index (experimental)

`infergrade capability-index run --one-queue ...` asks the benchmarks of a run at one model server that stays busy until
the last question. It is off by default.

## Why

Asked one after another, each benchmark ends with a stretch in which its last long replies are written alone. On a
llama.cpp server with a cache for each slot that stretch is worse than it looks: one decode step takes only neighbouring slots
together, so a few busy slots with free ones between them are slow. Asking more questions at once makes it longer.
With one queue the stretch is paid once for a run. It goes with asking each question once: a second asking of what ran out
would need another server with more context for each question, and so another stretch.

## How an ordinary run works

For each benchmark, `capability_index.py` builds a request (reply limit, context, how many at once) and calls the
lane, which starts a llama-server, starts the benchmark's harness with its own option for how many at once, waits, grades,
checks the replies against the server's log and stops the server. A second reply limit is another such round over the
replies that ran out. Then the saved replies are graded again offline. A stopped run continues from each folder's saved replies.

## How one queue works

1. **Which benchmarks.** Those with one reply for each question that are asked several at once: in the quick tier GPQA Diamond,
   MMLU-Pro, IFBench and LiveCodeBench. Others are asked afterwards as usual. All are asked once, with the tier's last
   reply limit. A tier that does not allow one asking, and a benchmark that would sample on a graphics card, is asked as usual.
2. **How many at once, with which context.** All share the largest context that one of them needs (40,960 tokens in the
   quick tier, where LiveCodeBench alone would have 34,816). The number comes from free memory at that context, or from
   `--slots`. Fewer than the usual several: the run says so and asks one benchmark after another.
3. **One server, a door for each benchmark.** Each harness asks an address of its own. The door lets a question through when the
   server has a free slot: of those that wait, first the ones of the benchmark that began first, then in the order they
   came. The request and the reply pass byte for byte.
4. **The next harness starts early**: when no more questions are left than fill the slots twice. So two harnesses run beside each
   other for a while, and seldom more.
5. **Programs are tested last.** LiveCodeBench tests the model's programs, in its sandbox as always, when no other benchmark has a
   question left. Their tests have time limits, and a busy server beside them could change a grade.
6. **Then the server is stopped** and each benchmark's replies are graded again offline, as usual.

The code is `public_harness_queue.py`. `public_harness._run_locked` takes a `lent` server in place of its own.

## Time limits of the harnesses

Both pinned harnesses (Inspect 0.3.298, EvalScope 1.16.0) use the OpenAI client, whose limit is on a silence: Inspect's from
`INSPECT_HTTP_REQUEST_TIMEOUT`, EvalScope's from `timeout` in its generation settings. The index sets both to 3,600 seconds.
While a question waits at the door, the harness gets the interim answer `HTTP/1.1 100 Continue` every two seconds and once
more when the question goes on. HTTP allows any number of these before the answer. The client reads them, leaves them out, and its limit
starts again. So it starts when the server has the question, as in an ordinary run: a wait at the door does not count, however long,
and only the writing of one reply has to fit in the limit.

Tried with whole runs of both real harnesses against a stand-in server, with a limit of 5 seconds
(`request_timeout_seconds`, the lane's field for both) and every slot taken away for 20 seconds in the middle:

| | Longest wait | Inspect, 50 questions | EvalScope, 30 questions |
|---|---|---|---|
| With the interim answers | 22 s | all answered, none tried again, none reached the server twice | the same |
| Without them | - | 7 answered, then the harness failed | its client gave up and tried again until a slot was free |

If a harness does give up a question, the door drops it, and the server stops writing if it had begun. A question
that is asked again after that is another draw. It shows as a start without an end in `queue/server.log`, and two whole replies to
one question would show as more generations than replies in `server_logged`. That is the same as without a queue.

Inspect also stops trying again once a question is older than `--timeout` (3,600 seconds), waiting included. That matters only for a
question whose request failed: it may then stay without a reply, and the run is continued as after any breakdown.

## What a report says

- **Scores** are of the same questions, reply limits, sampler and grading. A reply is another draw, as with another number at once.
- **Speed.** A benchmark's time overlaps with others', so its row has no time and no tokens a second, and its lane report has no
  `observed` section. The row's `one_queue` has the server's own figures: tokens, the seconds it wrote them in, the speed of
  one question in its slot, and how long questions waited. The report's `one_queue` has the time and speed of the whole
  queue, while all slots were busy, and after the last such moment.
- **Matching.** `one_queue` is part of a benchmark's recorded settings. `pool`, `compare` and `--batch next` keep such a run apart
  from an ordinary one, and the lane's own comparison refuses it, because it pairs times too. Two such runs match each
  other. Nothing suggests that scores move, but that is not measured on enough runs. `queued_alike` and `setup_of` in
  `capability_index_batches.py` are the places to change.
- **The server's log.** `queue/server.log` is the whole log. Each benchmark's `private/server.log` is the part about the server's start and its own
  replies, found by the length and time that the server gave with each reply (`private/queue.jsonl`, numbers only). So the check that
  the server's log accounts for every reply is as strict as before.

## Stopping and continuing

A stop reaches every benchmark, and the same command continues all that is left, in one queue again, with the number and
the context that the folder began with. After a killed Runner each benchmark's log is put together again from the whole
one. A benchmark that breaks down is continued with the others that did, up to three tries. If a program that LiveCodeBench tested may still
run, every other benchmark stops, nothing else starts, and the run ends as it does today. A folder that was begun without
`--one-queue` does not continue with it, or the other way round.

## Measured

MEASURED

## Not built

- A job from a Hub cannot ask for it, and `plan` does not estimate it.
- Tiers that ask again with a larger limit (standard, full).
- Sampling on NVIDIA cards.
