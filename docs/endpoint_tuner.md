# Endpoint tuner (experimental)

Answers one question for a machine with one or two NVIDIA cards:

> With my documents and this many people at once, which engine, card layout and cache
> settings answer within my time limit, and what do I give up?

It plans [endpoint-performance](endpoint_performance.md) runs one at a time, reads their
reports and says what they show. It starts no engine itself. Results stay on this machine and
feed no score or recommendation elsewhere.

**Status.** The search has only been tested against invented servers. No real server has been
tuned. Two things are missing before one can be:

- Something must write `cards.json`, the memory record of each card, beside every run.
  Without it a run counts for nothing, and the search stops after three.
- The performance lane can start one llama.cpp server on one card or split across two. It
  cannot yet start vLLM, put two copies behind one address, or change cache or batch
  settings. Its longest document request has about 2,700 tokens, so a specification with
  longer requests is refused. Whatever could not be tested is listed in the answer.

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
- `objective` is `on_time_per_second` or `fewest_cards`.
- A model may have `"dense_cache": {"layers": 32, "kv_heads": 8, "head_dim": 128}`. Leave it
  out unless the model stores its cache this way.
- All listed cards are charged for the length of every run, used or not.

`cards.json`, one per run folder, has the lowest free memory during warm-up and load, and the
most memory the run added:

```json
{"cards_version": "infergrade.endpoint_tuner_cards.experimental_v1", "source": "nvidia-smi",
 "cards": [{"index": 0, "name": "NVIDIA GeForce RTX 4090", "memory_total_mb": 24564, "lowest_free_mb": 9000, "added_mb": 15100}]}
```

List every card, including unused ones.

## How it searches

1. **Skip only the impossible.** A setup is skipped if 85% of the model file, plus the cache
   when its layout is known, cannot fit beside the reserve. An engine may keep the rest of
   the file in main memory. With an unknown cache layout it is tried.
2. **Layouts first,** at your number of sessions: one card, two copies, split. The window is
   the smallest of 4K, 8K, 16K and 32K that holds your longest request and its reply.
3. **Change only what binds.** Out of memory: try the reduced cache. Too slow or too close: try
   one session, and if that is fast enough, smaller batches.
4. **Confirm** the best two or three, and one that needs fewer cards, on at least three fresh
   server starts each, in alternating order. The runs that picked them no longer count.
5. **Go outward** from the winner and the runner-up to more sessions and larger windows until
   something fails. If nothing works at your target, go down instead.

A run starts only if its whole time limit still fits in the budget.

## When one run is enough

Each run sends 90 requests: 30 first questions, 30 follow-ups and 30 new documents. Each kind
must meet the target. Otherwise fast follow-ups could hide slow first questions.

| Decision | Rule, with 95% as the example |
|---|---|
| One run shows a pass | At most 1 of 90 late, and for each kind the time that 95% stay under is at most 80% of the limit |
| One run shows a miss | At least 6 of 30 of one kind, or 11 of all 90, are more than 10% over the limit or unanswered |
| Otherwise | Repeat, up to three runs. Then it is unresolved |
| A finalist is confirmed | Each kind passes on counts alone: at most 1 late of 90 after three starts, 2 of 120 after four, 3 of 150 after five |

The counts follow from two limits. A setup exactly at the target would do well enough to pass
at most 10% of the time, and badly enough to fail at most 1% of the time. 98% is the highest
share you can ask for, because five starts cannot confirm more.

These things always prevent a pass: a server that died once, less free memory than the
reserve on any card, requests shorter than yours, text reused that should have been new, an
unfinished run, or a missing memory record.

## The answer

- **Recommended:** the confirmed setup with the most replies per second that began on time
  and ended by themselves. If another is too close to tell apart, it says so and prefers
  fewer cards. "Best" means best of the setups it lists as tested.
- **Next failure:** the nearest larger load that failed, and why. Without one it says that no
  maximum is known.
- **Cheapest alternative,** with its rate and slowest kind of question.
- **Grid** of window against sessions: meets target, too slow, memory limit, quality loss,
  unresolved, untested. Nothing is filled in for a point that was not run. Each cell says how
  many starts it rests on.
- **Unresolved** if the budget ran out or the results are too close.

Speed says nothing about whether answers are right. `--quality` takes checks made elsewhere,
each for one setup, window and number of sessions. Without one the answer says that quality
at this load was not checked.

```json
{"quality_version": "infergrade.endpoint_tuner_quality.experimental_v1", "evidence": "measured",
 "checks": [{"setup": {"model": "my-model-q4", "engine": "llama_cpp", "layout": "one_card", "cache": "native", "batch": "standard"},
             "context_tokens": 8192, "sessions": 4, "outcome": "no_loss", "report_sha256": "<sha256>"}]}
```

`outcome` is `no_loss`, `loss` or `unresolved`.

## How often it is wrong

**These are simulations.** They show how the rules behave on invented servers whose true answer
is known. They say nothing about any engine, card or model. Each row is 400 invented machines
with 4 GPU-hours each. "One run each" is a simple rule for comparison: run each
layout once and take the fastest whose average share meets the target.

| Invented server | Right | Works, but slower than the best | Unresolved | **False** | False with one run each |
|---|---|---|---|---|---|
| Smooth | 98% | 2% | 0% | 0% | 0% |
| Runs out of memory suddenly | 98% | 2% | 0% | 0% | 0% |
| Noisy, close to the target | 19% | 0% | 80% | 0.8% | 22% |
| Splitting helps | 98% | 0% | 2% | 0% | 0% |
| Two copies help | 92% | 0% | 8% | 0% | 3% |
| Caching hides slow first questions | 95% | 4% | 2% | 0% | 39% |
| Two engines | 98% | 0% | 2% | 0% | 0.2% |
| Nothing meets the target | 79% | 0% | 21% | 0% | 0% |
| Dies in 30 to 100% of starts | 92% | 0% | 3% | 4% | 38% |
| **Dies in 5 to 30% of starts** | 50% | 0% | 1% | **50%** | 81% |

"Right" is a setup within 5% of the true best rate, or a correct statement that none meets the
target. "False" is a recommended setup that does not truly meet the target, or a wrong
statement that none does.

- **It cannot catch a server that fails now and then.** Four starts are too few, and the answer
  says so every time. In 77 of the 198 false cases it also reported a failure of the same setup
  at another load.
- Without the two dying servers, 3 of 3,935 grid cells marked "meets target" were wrong, and 15
  of 4,225 marked "too slow". Nine of those 15 were on the noisy server.
- The median search took 1.1 to 3.5 of its 4 GPU-hours, except 0.7 when only a split fitted.
  None went over.
- **A small budget gives fewer answers, not more false ones.** With 1 GPU-hour the noisy server
  was unresolved in 95% of searches, two copies in 80% and two engines in 64%. False answers
  stayed at 0% except for the dying servers, at 4.5% and 47%.

Close to the target it prefers no answer. This is one setup whose true share on time is known,
with a target of 95%:

| True share | 90% | 92% | 94% | 95% | 96% | 97% | 98% | 99% | 99.5% |
|---|---|---|---|---|---|---|---|---|---|
| The search says it meets the target | 0% | 0% | 0.2% | 0.8% | 2% | 6% | 20% | 59% | 87% |

To repeat both tables (about 90 seconds):

```bash
export PYTHONPATH=python/runner-core/src:python/runner-core/tests
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --gpu-hours 1
python3 python/runner-core/tests/simulated_endpoints.py --seeds 400 --borderline
```

The invented servers are kinder than real ones. Their requests are independent of each other,
and they do not slow down as a card warms up.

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
- Out of memory is recognized by phrases in the server's log, which were not tried on CUDA.
- If several model files are compared, only speed is. A smaller file may answer worse.
