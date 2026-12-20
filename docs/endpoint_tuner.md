# Endpoint tuner (experimental)

Answers one question for a machine with one or two NVIDIA cards:

> With my documents and this many people at once, which engine, card layout and cache
> settings answer within my time limit, and what do I give up?

It plans [endpoint-performance](endpoint_performance.md) runs one at a time, reads their
reports and says what they show. It starts no engine itself. Results stay on this machine and
feed no score or recommendation elsewhere.

**Status.** Tested only against invented servers. No real server has been tuned.

**A recommendation needs one long run** on one server start. Without it the best answer is "met in
short tests only". A short test lasts about two minutes. On invented servers that slow down with time, short tests alone
named a setup that does not hold up in 70 to 89% of searches.

**What it still gets wrong with the long run.** On invented servers it recommended a setup that does
not hold up in

- 33% of searches if 10 to 40% of starts are slow, and 27% if 5 to 30% of starts fail,
- 69% if warming up has a time constant of 30 minutes and there is budget to try many setups. With
  15 minutes it is 25%, with 5 minutes 2%.

[All rates, and what it would cost to lower them](#how-often-it-is-wrong), are below.

**What it cannot try yet.** The performance lane starts one llama.cpp server on one card or
split across two. The tuner cannot use its vLLM yet, put two copies behind one address, or change
cache or batch settings. Whatever could not be tested is listed in the answer.

## Use

```bash
infergrade endpoint-tune plan --spec spec.json --runs runs
infergrade endpoint-tune report --spec spec.json --runs runs
```

`plan` writes `runs/001/request.json` and prints the command that runs it. Do that, then ask
for the next plan. The plan depends only on the specification and the results so far, so you
can stop and continue at any time. `report` works at any point; `--json` gives everything.
It exits with 0 for an answer, 3 if it is unresolved or rests on short tests only, and 2 for a refusal.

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
  "budget": {"gpu_hours": 4.0, "trial_seconds": 600, "long_run_minutes": 20}
}
```

- `cards` is what `nvidia-smi` shows on the idle machine, for example in the inventory of
  [server packet A](server_packet_a.md). A run on other cards is refused.
- `engines` may also name `vllm` (with `{}`), `caches` may add `reduced`, `batches` may add
  `small`. Nothing else is accepted, and no field is passed to a shell.
- `objective` is `on_time_per_second` or `fewest_cards`. Two others do not exist yet: fastest
  first answer, and most people at once.
- `workload` is one of:

  | Name | Longest request | Use it for |
  |---|---|---|
  | `document-chat-30-v1` | about 2,700 tokens at any window | passages found by a search |
  | `contract-chat` | 2,995, 6,593, 13,967 or 29,034 tokens, in the lane's own [workload](endpoint_performance.md#long-documents) for 4K, 8K, 16K or 32K | whole documents, with replies of up to 512 tokens |

  The window is the smallest whose requests are as long as yours. Longer requests are refused. Lengths
  are counted with one tokenizer. If your model counts fewer, name a slightly shorter length.
- `trial_seconds` is the time limit of one run at your number of sessions, besides reading. Runs with fewer
  sessions get more, because the same 90 questions take them longer. Time to read the documents is added at
  1,500 tokens per second: 3 minutes for `document-chat-30-v1`, 24 for the longest contracts.
- `long_run_minutes` is from 10 to 120, and 20 if left out. Twice that time on every card is kept from
  the start, for loading and for a server that slows down: 1.3 GPU-hours with two cards. With long
  contracts four rounds of reading take longer, so it is 2 at 16K and 3.6 at 32K. If that is
  more than half of the budget there is no long run, and the answer says so.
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

List every card, including unused ones. If another program computed on a card during a run, the
answer names the card, the run and the reason from `not_attributable_because`. Memory figures that are null are never used.

## How it searches

1. **Skip only the impossible.** A setup is skipped if 85% of the model file, plus the cache
   when its layout is known, cannot fit beside the reserve. An engine may keep the rest of
   the file in main memory. With an unknown cache layout it is tried.
2. **Layouts first,** at your number of sessions: one card, two copies, split.
3. **Change only what binds.** Out of memory, or certain not to fit: try the reduced cache. Too
   slow or too close: try one session, and if that is fast enough, smaller batches.
4. **Confirm** the best two or three, and one that needs fewer cards, on at least three fresh
   server starts each, in alternating order. The runs that picked them no longer count.
5. **One long run** for the best confirmed setup, [see below](#the-long-run). If it fails, the next
   setup becomes the best and gets its own, if the budget allows.
6. **Go outward** from the winner and the runner-up to more sessions and larger windows until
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

## The long run

The 90 requests are repeated without a pause on **one server start**, at your number of sessions.
Restarting would let the cards cool, so several short runs prove nothing about a warm card.

The **last 270 requests** are judged by themselves, because an average would let the cool start hide a
warm end. The counts are those of a finalist: at most 1 late of 90 per kind. The whole run must hold
too, because it has the most requests to show a rare problem. The answer puts the first 90 requests
beside the last 270, with each card's temperature in the first minute, when the last part began, and at
the end. If it still rises between the last two, the card had not settled.

**Why 20 minutes.** We have not measured how long these cards take to settle. Twenty minutes is four
time constants if that is 5 minutes, which leaves 2% of the change unseen. At 15 minutes a quarter is
unseen, and at 30 minutes half. The table shows what each length misses on invented servers that slow
down by 30 to 80%, with 20 GPU-hours, so that the search can try one setup after another:

| Long run | False if the time constant is 5 minutes | 15 minutes | 30 minutes | GPU-hours kept, two cards |
|---|---|---|---|---|
| 10 minutes | 5% | 56% | 85% | 0.67 |
| **20 minutes, the default** | 2% | 25% | 69% | 1.33 |
| 40 minutes | 0.5% | 2% | 7% | 2.67 |
| 60 minutes | 0.8% | 1% | 0.8% | 4.00 |

Every further setup that gets a long run is another chance to pass by luck. With only 4 GPU-hours
there is usually time for one, so the rates in the main table below are lower.

## What prevents a pass

**Failed starts.** A setup whose server died never passes at that load, and must show five fresh
starts instead of three at any other. One whose server never came up, for any reason but
memory, cannot pass at any load, because nothing explains the failure. The answer lists every
failed start. There is no way to wave one through. If you know the cause, fix it and start a new
search in a new folder.

These also prevent a pass: less free memory than the reserve on any card, requests shorter than
yours, text reused that should have been new, an unfinished run, or a missing memory record. An
unfinished run can still show a miss.

**Reports are checked**, with the rules of the speed comparison. The request must be the planned one,
with no setting the tuner does not know. A report that calls itself simulated, estimated or replayed is
refused, and so is one whose figures do not follow from its requests or whose requests end before they
start. The same requests under other notes are one run, not two. Each run must have begun after the one
before it ended. A report from a Mac is refused. A run counts for nothing if the server's log does not
confirm the sampler, or if nothing shows that every prompt was read whole (`shortened_prompts` must be 0).
It cannot pass if, in any 90 of its requests, fewer than 75% of the planned sessions were busy on average
over time. An honest run of four sessions averages about 3.75, because only the last conversations
drain alone; two at a time with one burst of four averages about 2. When request times vary widely the
rule can also block an honest run: with eight sessions and a log spread of 1.0, 42% of schedules fell
below it. That costs an answer, never gives a false one. A long run
cannot pass if its last round was clearly slower than its first (`slower_at_the_end`). Its length is the time with
requests open, from the requests' own clocks: idle client time and the client's drain do not count,
and a run with no request open for more than 10 seconds cannot pass, because the cards could rest.
What it is charged is still the whole time it took.

Requests must also agree with themselves: an answer has at least one token, a reused prompt part fits
in its prompt, flags are true or false, and in a conversation each question starts after the answer
before it.

## The answer

- **First line:** met, met in short tests only, not met, or unresolved. Without a long run it says
  that long use was not tested, and nothing is called recommended.
- **Best setup:** the confirmed one with the most replies per second that began on time
  and ended by themselves. If another is too close to tell apart, it says so and prefers
  fewer cards. `recommended` in the JSON is empty until it has passed its long run.
- **Long runs:** start and end side by side, also for setups that failed.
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
- **Not covered:** slowdown that takes longer than the runs, requests in bursts or on their own schedule,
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
with 4 GPU-hours each, worst first. "False" is a wrong statement that nothing meets the target, or a
setup that does not truly meet it: before the long run one named as the best, after it one that is
recommended. "Short tests only" is the share whose best setup
never got its long run, so nothing was recommended.

| Invented server | False before the long run | **False after it** | Right | Works, but slower than the best | Short tests only | Unresolved |
|---|---|---|---|---|---|---|
| **Slow in 10 to 40% of starts** | 40% | **33%** | 55% | 2% | 8% | 2% |
| **Fails in 5 to 30% of starts** | 44% | **27%** | 66% | 0.2% | 5% | 2% |
| **Slows down by 30 to 80%, time constant 30 minutes** | 89% | **about 15 to 20%** | 7% | 0% | 53% | 26% |
| Late answers come 8 to 20 at a time | 34% | **3%** | 2% | 1% | 10% | 84% |
| Slows down by 30 to 80%, time constant 15 minutes | 89% | **3%** | 4% | 0% | 57% | 36% |
| Fails in 30 to 100% of starts | 4% | **1%** | 93% | 0.2% | 3% | 4% |
| Slow after a run that used both cards | 0% | **0.5%** | 2% | 3% | 4% | 91% |
| Slows down by 30 to 80%, time constant 5 minutes | 70% | **0%** | 2% | 0% | 21% | 77% |
| Smooth | 0% | **0%** | 93% | 7% | 0% | 0% |
| Runs out of memory suddenly | 0% | **0%** | 93% | 7% | 0% | 0.2% |
| Noisy, close to the target | 0% | **0%** | 6% | 0% | 5% | 89% |
| Splitting helps | 0% | **0%** | 94% | 0% | 0% | 6% |
| Two copies help | 0% | **0%** | 83% | 0% | 7% | 10% |
| Caching hides slow first questions | 0% | **0%** | 93% | 4% | 3% | 1% |
| Two engines | 0% | **0%** | 85% | 0.2% | 13% | 2% |
| Nothing meets the target | 0% | **0%** | 8% | 0% | 0% | 93% |

The 30-minute row varies with the seeds: three sets of 400 gave 14%, 17% and 20.5%.

"Right" is a setup within 5% of the true best rate, or a correct statement that none meets the
target. A server that slows down is judged fully warm. A time constant is the time for about two
thirds of the change.

- **The shares above are of all searches, not of the recommendations.** Of those actually made, wrong were:
  66% at a time constant of 30 minutes (54 of 82), 59% with bursts (13 of 22), 39% at 15 minutes (11 of
  28), 37% with slow starts and 29% with failing ones. In the slowdown and burst rows hardly any setup
  truly works, so what passes is mostly luck.
- **The long run costs answers.** More searches end unresolved or with short tests only, because a third of the
  budget is kept for it. With 1 GPU-hour there is no long run and so never a recommendation.
- If one run slows the next, good setups look too slow. Nine of ten such searches end unresolved.
- None of the searches went over its budget.

**What it would cost to catch slow and failing starts.** Each cell has the false share after the long run and
the median GPU-hours of a search with no budget limit, from 200 machines:

| Setting | Slow in 10 to 40% of starts | Fails in 5 to 30% of starts | Late answers in bursts |
|---|---|---|---|
| **3 starts, 20 minutes: the default** | 32%, 2.7 h | 32%, 2.4 h | 9%, 6.3 h |
| 6 starts | 14%, 3.2 h | 19%, 3.0 h | 10%, 7.7 h |
| 9 starts | 7%, 3.8 h | 8%, 3.7 h | 10%, 8.6 h |
| 12 starts | 4%, 4.3 h | 7%, 4.2 h | 8%, 9.3 h |
| 20 starts | 1%, 5.8 h | 2%, 5.6 h | 6%, 10.8 h |
| 40 minutes | 32%, 3.3 h | 32%, 3.1 h | 6%, 7.5 h |
| 60 minutes | 31%, 4.1 h | 28%, 3.9 h | 5%, 8.5 h |
| 120 minutes | 31%, 6.3 h | 26%, 6.2 h | 3%, 10.8 h |

- **Slow or failing starts:** 9 fresh starts per finalist bring both below 10%, for about 1.1 to 1.3
  more GPU-hours. A longer run does not help, because it is still one start.
- **Bursts:** the long run already brings them below 10%, because it asks about a thousand questions. With short
  tests alone, 20 starts per finalist still left 21% false.

**Close to the target it prefers no answer.** This is one setup whose true share on time is known,
with a target of 95%:

| True share | 90 to 94% | 95% | 96% | 97% | 98% | 99% | 99.5% |
|---|---|---|---|---|---|---|---|
| Met in short tests | 0% | 0.5% | 2% | 8% | 24% | 55% | 85% |
| Met, after the long run | 0% | 0.3% | 0% | 2% | 12% | 37% | 70% |

If late requests come 20 at a time, a true 94% passes the short tests in 30% of searches and the long
run in 5%. With 8 at a time it is 9% and 0%.

To repeat the tables (about 15 minutes, mostly for `--cost`). The table of lengths uses `--gpu-hours 20
--minutes N` with `--surface "slows down, time constant 5 minutes"` and so on:

```bash
export PYTHONPATH=python/runner-core/src:python/runner-core/tests
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --gpu-hours 1
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --borderline
python3 python/runner-core/tests/simulated_endpoints.py --seeds 200 --cost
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
- With `document-chat-30-v1` a larger window shows what fits in memory. It does not show how longer
  documents perform, and the answer says so. With `contract-chat` a pass at another window needs
  requests that the next smaller one could not hold.
- It measures a fixed number of people who each wait for their answer. It does not measure
  requests that arrive on their own schedule or in bursts.
- Runs that were planned and then deleted from the end of the folder, or a search started over
  until it looks good, cannot be noticed. A gap in the numbers is refused.
- Out of memory is recognized by phrases in the server's log, which were not tried on CUDA.
- If several model files are compared, only speed is. A smaller file may answer worse.
