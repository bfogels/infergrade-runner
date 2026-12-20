# Endpoint tuner (experimental)

Answers one question for a machine with one or two NVIDIA cards:

> With my documents and this many people at once, which engine, card layout and cache
> settings answer within my time limit, and what do I give up?

It plans [endpoint-performance](endpoint_performance.md) runs one at a time, reads their
reports and says what they show. It starts no engine itself. Results stay on this machine and
feed no score or recommendation elsewhere.

**Status.** Tested only against invented servers. No real server has been tuned.

**What it gets wrong.** On invented servers it recommended a setup that does not hold up in

- 94% of searches if the server slows down while it runs, because each test lasts about two minutes,
- 47% if late answers come in bursts,
- 42% if 10 to 40% of starts are slow, and 30% if 5 to 30% of starts fail.

Treat a recommendation as the best candidate for a long test, not as proof.
[All rates](#how-often-it-is-wrong) are below.

**What it cannot try yet.** The performance lane starts one llama.cpp server on one card or
split across two. It cannot start vLLM for the tuner, put two copies behind one address, or
change cache or batch settings. Its document requests have up to about 2,700 tokens, so a
specification with longer ones is refused. Whatever could not be tested is listed in the answer.

## Use

```bash
infergrade endpoint-tune plan --spec spec.json --runs runs
infergrade endpoint-tune report --spec spec.json --runs runs
```

`plan` writes `runs/001/request.json` and prints the command that runs it. Do that, then ask
for the next plan. The plan depends only on the specification and the results so far, so you
can stop and continue at any time. `report` works at any point; `--json` gives everything.
It exits with 0 for an answer, 3 for unresolved and 2 for a refusal.

```json
{
  "spec_version": "infergrade.endpoint_tuner_spec.experimental_v1",
  "evidence": "measured",
  "cards": [
    {"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_mb": 24564, "memory_free_mb": 24100},
    {"index": 1, "name": "NVIDIA GeForce RTX 4090", "memory_total_mb": 24564, "memory_free_mb": 24100}
  ],
  "models": [{"label": "my-model-q4", "format": "gguf", "path": "/models/m.gguf", "sha256": "<sha256>", "size_bytes": 9000000000}],
  "engines": {"llama_cpp": {"binary": "/path/llama-server", "binary_sha256": "<sha256>"}},
  "options": {"layouts": ["one_card", "two_copies", "split"], "caches": ["native"], "batches": ["standard"]},
  "workload": "document-chat-30-v1",
  "requests": {"longest_tokens": 2500, "reply_tokens": 512, "thinking": false},
  "sessions": 4,
  "target": {"first_answer_ms": 2000, "share": 0.95},
  "reserve_mb_per_card": 2048,
  "objective": "on_time_per_second",
  "budget": {"gpu_hours": 4.0, "trial_seconds": 600}
}
```

- `cards` is what `nvidia-smi` shows on the idle machine, for example in the inventory of
  [server packet A](server_packet_a.md). A run on other cards is refused.
- `engines` may also name `vllm` (with `{}`), `caches` may add `reduced`, `batches` may add
  `small`. Nothing else is accepted, and no field is passed to a shell.
- `objective` is `on_time_per_second` or `fewest_cards`. Two others do not exist yet: fastest
  first answer, and most people at once.
- `trial_seconds` is the time limit of one run at your number of sessions. Runs with fewer
  sessions get more, because the same 90 questions take them longer.
- A model may have `"dense_cache": {"layers": 32, "kv_heads": 8, "head_dim": 128}`. Leave it
  out unless the model stores its cache this way.
- All listed cards are charged for the length of every run, used or not.

**Memory evidence.** Every run needs a record of each card's memory, or it counts for nothing,
and the search stops after three. If the report has `card_readings`, those are used. A report
without them needs a `cards.json` beside it in the run folder, with the lowest free memory, the most
memory the run added, and the SHA-256 of that `report.json`:

```json
{"cards_version": "infergrade.endpoint_tuner_cards.experimental_v1", "source": "nvidia-smi", "report_sha256": "<sha256>",
 "cards": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_mb": 24564, "lowest_free_mb": 9000, "added_mb": 15100}]}
```

List every card, including unused ones.

## How it searches

1. **Skip only the impossible.** A setup is skipped if 85% of the model file, plus the cache
   when its layout is known, cannot fit beside the reserve. An engine may keep the rest of
   the file in main memory. With an unknown cache layout it is tried.
2. **Layouts first,** at your number of sessions: one card, two copies, split. The window is
   the smallest of 4K, 8K, 16K and 32K that holds your longest request and its reply.
3. **Change only what binds.** Out of memory, or certain not to fit: try the reduced cache. Too
   slow or too close: try one session, and if that is fast enough, smaller batches.
4. **Confirm** the best two or three, and one that needs fewer cards, on at least three fresh
   server starts each, in alternating order. The runs that picked them no longer count.
5. **Go outward** from the winner and the runner-up to more sessions and larger windows until
   something fails. If nothing works at your target, try fewer sessions instead.

A run starts only if its whole time limit still fits in the budget.

## When one run is enough

Each run sends 90 requests: 30 first questions, 30 follow-ups and 30 new documents. Each kind
must meet the target. Otherwise fast follow-ups could hide slow first questions.

| Decision | Rule, with 95% as the example |
|---|---|
| One run shows a pass | At most 1 of 90 late, and for each kind the time that 95% stay under is at most 80% of the limit |
| One run shows a miss | At least 6 of 30 of one kind, or 11 of all 90, are more than 50% over the limit or unanswered |
| Otherwise | Repeat, up to three runs. From two runs on, those counts apply at the limit itself. After three it is unresolved |
| A finalist is confirmed | Each kind passes on counts alone: at most 1 late of 90 after three starts, 2 of 120 after four, 3 of 150 after five |

The counts follow from two limits. A setup exactly at the target would do well enough to pass
at most 10% of the time, and badly enough to fail at most 1% of the time. **This holds only if
late requests are independent of each other.** If they come in bursts, far more bad setups pass
(see below). 98% is the highest share you can ask for, because five starts cannot confirm more.

**Failed starts.** A setup whose server died never passes at that load, and must show five fresh
starts instead of three at any other. One whose server never came up, for any reason but
memory, cannot pass at any load, because nothing explains the failure. The answer lists every
failed start. There is no way to wave one through. If you know the cause, fix it and start a new
search in a new folder.

These also prevent a pass: less free memory than the reserve on any card, requests shorter than
yours, text reused that should have been new, an unfinished run, or a missing memory record. An
unfinished run can still show a miss.

**Reports are checked.** The request must be the planned one, with no setting the tuner does not
know. Drain time, rates and reuse are worked out again from the requests. Each run must have
begun after the one before it ended, so a copied run is refused. A report from a Mac is refused.

## The answer

- **Recommended:** the confirmed setup with the most replies per second that began on time
  and ended by themselves. If another is too close to tell apart, it says so and prefers
  fewer cards.
- **Right below it, how sure that is:** how many starts failed or were slow, and how often the
  server could still do so without it having shown. After four clean starts that is up to 53% of
  starts, after three 63%. Also how long each test lasted.
- **Still open:** setups that looked faster or use fewer cards and were not settled.
- **Next failure:** the nearest larger load that failed, and why. Without one it says that no
  maximum is known.
- **Cheapest alternative:** one that uses fewer cards, or why there is none. A setup that costs
  the same is called the runner-up.
- **Grid** of window against sessions: meets target, too slow, memory limit, quality loss,
  unresolved, untested, each with its number of starts. Nothing is filled in for a point that was
  not run. "(1)" means that the cell rests on one run.
- **Not tested:** every option you asked for that was not tried at your load, and why.
- **Not covered:** slowdown from heat or long use, requests in bursts or on their own schedule,
  and the objectives that do not exist yet.
- **Unresolved** if the budget ran out, the results are too close, or a server failed to start.

Speed says nothing about whether answers are right. `--quality` takes checks made elsewhere,
each for one setup, window and number of sessions, with the SHA-256 of the report behind it.
Without one the answer says that quality at this load was not checked.

```json
{"quality_version": "infergrade.endpoint_tuner_quality.experimental_v1", "evidence": "measured",
 "checks": [{"setup": {"model": "my-model-q4", "engine": "llama_cpp", "layout": "one_card", "cache": "native", "batch": "standard"},
             "context_tokens": 8192, "sessions": 4, "outcome": "no_loss", "report_sha256": "<sha256>"}]}
```

`outcome` is `no_loss`, `loss` or `unresolved`.

## How often it is wrong

**These are simulations.** They show how the rules behave on invented servers whose true answer
is known. They say nothing about any engine, card or model. Each row is 400 invented machines
with 4 GPU-hours each, worst first. "False" is a recommended setup that does not truly meet the
target, or a wrong statement that none does. "One run each" is a simple rule for comparison: run each
layout once and take the fastest whose average share meets the target.

| Invented server | **False** | Right | Works, but slower than the best | Unresolved | False with one run each |
|---|---|---|---|---|---|
| **Slows down by 30 to 80% as it runs** | **94%** | 6% | 0% | 0% | 93% |
| **Late answers come 8 to 20 at a time** | **47%** | 8% | 3% | 42% | 77% |
| **Slow in 10 to 40% of starts** | **42%** | 57% | 1% | 0% | 73% |
| **Fails in 5 to 30% of starts** | **30%** | 69% | 0% | 1% | 81% |
| Slow after a run that used both cards | 10% | 11% | 4% | 75% | 0% |
| Fails in 30 to 100% of starts | 0.5% | 97% | 0% | 3% | 35% |
| Noisy, close to the target | 0.5% | 15% | 0% | 85% | 25% |
| Caching hides slow first questions | 0% | 97% | 3% | 1% | 34% |
| Two copies help | 0% | 95% | 0% | 6% | 3% |
| Splitting helps | 0% | 98% | 0% | 2% | 0% |
| Runs out of memory suddenly | 0% | 93% | 7% | 0% | 0% |
| Smooth | 0% | 93% | 7% | 0% | 0% |
| Two engines | 0% | 99% | 0% | 1% | 0% |
| Nothing meets the target | 0% | 100% | 0% | 0% | 0% |

"Right" is a setup within 5% of the true best rate, or a correct statement that none meets the
target. A server that slows down is judged at its warm speed.

- **A short test cannot see a slow change.** Warming up takes 15 minutes in these servers, and a
  test puts them under load for about 2.
- **Few starts cannot see a rare problem.** Three to five starts miss many servers that are bad in
  every fifth one. That is why the answer gives the number beside the recommendation.
- If one run slows the next, the error goes the other way: 72 of 158 cells marked "too slow" were wrong.
- In the eight rows without such problems, 2 of 3,297 cells marked "meets target" and 4 of 3,193
  marked "too slow" were wrong.
- The median search took 0.8 to 3.4 of its 4 GPU-hours. None went over.
- With 1 GPU-hour most rows have more unresolved searches and no more false ones. Two get worse:
  failing starts give 46% false answers (5 to 30% of starts) and 4% (30 to 100%), because fewer
  starts are seen.

**Close to the target it prefers no answer, unless late requests come together.** This is one setup
whose true share on time is known, with a target of 95%:

| True share | 90% | 92% | 94% | 95% | 96% | 97% | 98% | 99% | 99.5% |
|---|---|---|---|---|---|---|---|---|---|
| The search says it meets the target | 0% | 0% | 0% | 0.5% | 2% | 8% | 24% | 55% | 85% |

| Late requests come | one at a time | 8 at a time | 20 at a time |
|---|---|---|---|
| Says a true 94% meets 95% | 0% | 9% | 30% |
| Says a true 90% meets 95% | 0% | 0.8% | 11% |

With three layouts to choose from there are three chances for this, so the rate in the first
table is higher.

To repeat the tables (about two minutes):

```bash
export PYTHONPATH=python/runner-core/src:python/runner-core/tests
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --gpu-hours 1
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --borderline
```

## Keeping simulations apart

Specification, plan, run and answer each say `simulated` or `measured`. A search refuses a run
or quality check of the other kind, a run from another specification, and the same report
twice. Simulated answers have their own version name and begin with a warning. The commands
above accept only measured runs. The invented servers are in the test folder and are not part
of the installed package.

## Limits

- Every run of `document-chat-30-v1` sends the same 30 conversations with a new random mark.
  Fresh starts are fresh for the cache, not new questions.
- With that workload a larger window shows what fits in memory. It does not show how longer
  documents perform, and the answer says so.
- It measures a fixed number of people who each wait for their answer. It does not measure
  requests that arrive on their own schedule or in bursts.
- Runs that were planned and then deleted from the end of the folder, or a search started over
  until it looks good, cannot be noticed. A gap in the numbers is refused.
- Out of memory is recognized by phrases in the server's log, which were not tried on CUDA.
- If several model files are compared, only speed is. A smaller file may answer worse.
