# Public benchmark lane (experimental)

Runs a pinned, unmodified public benchmark harness against one local model
server, then regrades the saved replies offline. Runner starts or attaches to
the server, calls the harness's own command line, reads its logs and counts
outcomes. The harness writes every prompt and grades every reply.

Results stay on this machine. They are not result bundles, feed no score and
appear in no ranking. These panels test the machinery and estimate cost. They are
too small to compare models.

| Panel | Benchmark | Harness | Items |
|---|---|---|---|
| `ifbench-30-v1` | IFBench | EvalScope 1.16.0 | 30 of 300 |
| `ifbench-300-v1` | IFBench | same | All 300, among them the 30 above |
| `mmlu-pro-28-v1` | MMLU-Pro | Inspect 0.3.298, inspect-evals 0.30.0 | 2 in each of 14 subjects |
| `bbeh-mini-46-v1` | BBEH mini | same | 2 in each of 23 tasks |
| `bbeh-mini-460-v1` | BBEH mini | same | All 460, 20 in each task, among them the 46 above. The published set asks one question in two items with two answer keys. Both are kept |
| `mmlu-pro-compare-350-v1`, `-700-v1`, `-1000-v1` | MMLU-Pro | same | The first 350, 700 or 1,000 of one fixed order, without the 28 above |
| `gpqa-diamond-50-v1`, `-100-v1`, `-198-v1` | GPQA Diamond | Inspect, as above | The first 50 or 100 of one fixed order, or all 198. Each smaller panel is the start of the next. See [GPQA Diamond](#gpqa-diamond) |
| `super-gpqa-26-v1` | SuperGPQA | EvalScope 1.16.0 | 2 in each of 13 disciplines |
| `mrcr-2needle-12-v1` | OpenAI MRCR | EvalScope 1.16.0 | 12 with 2 needles and 16K to 32K tokens |
| `mrcr-{2,4,8}needle-{8k,16k,32k,64k,128k}-v1`, `mrcr-8needle-32k-24-v1` | OpenAI MRCR | EvalScope 1.16.0 | Every item of one upstream length bin, 94 to 106, or the first 24. See [MRCR](mrcr.md) |
| `longbench-v2-docs-24-v1`, `-88-v1` | LongBench v2 | EvalScope 1.16.0 | 24 or 88 questions about whole documents, several at once if asked. See [document questions](document_questions.md) |
| `scicode-6-v1`, `scicode-59-v1` | SciCode | Inspect 0.3.298, inspect-evals 0.30.0 | 6 problems with 23 steps, and the other 59 with 268 |
| `bfcl-multi-turn-40-v1` | BFCL multi-turn | Inspect, as above | 10 whole tool conversations in each of 4 categories. [Diagnostic only](bfcl_multi_turn.md) |
| `bfcl-single-turn-40-v1`, `-120-v1`, `-360-v1` | BFCL single-turn | Inspect, as above | 4, 12 or up to 40 single requests with tools in each of 10 categories, 359 in the largest. Each smaller panel is the start of the next. See [BFCL single-turn](bfcl_single_turn.md) |
| `livecodebench-v6-30-v1`, `-90-v1`, `-168-v1` | LiveCodeBench | EvalScope 1.16.0 | 30, 90 or 168 of the 175 contest problems that release 6 added. Each smaller panel is the start of the next. **Grading runs code that the model wrote,** each problem's program in a sandbox of its own and never on the machine itself, and the request has to say that it may. A program can pass its own problem without solving it, so these are no trusted public scores, and each report says so. See [LiveCodeBench](livecodebench.md) |
| `tau2-retail-12-v1`, `-36-v1`, `-114-v1` | tau2-bench retail | Inspect, as above | 12, 36 or all 114 customer service conversations with tools. Each smaller panel is the start of the next. A second model plays the customer, and scores compare only between runs with the same one. See [tau2-bench retail](tau2.md) |
| `automation-bench-12-v1`, `-30-v1`, `-102-v1` | AutomationBench | EvalScope 1.16.0, in an environment of its own | 2, 5 or 17 business tasks in each of 6 domains, done with the tools of simulated apps. Each smaller panel is the start of the next. Prepared with `prepare --harness automation`, which needs Python 3.13. See [AutomationBench](automation_bench.md) |

**Do not put these scores beside published ones without checking how those were made.** A panel is a part of a benchmark, and
the settings differ. MMLU-Pro is asked without worked examples, the default of inspect-evals, which also has an option
for up to five. GPQA Diamond is asked once for each question, where inspect-evals asks four times unless told otherwise.
IFBench has a strict and a loose score. Runner puts the loose one first, EvalScope the strict one. Reports show both.

Two benchmarks are diagnostics with weight 0: BFCL multi-turn and SuperGPQA. Every report, regrade and
comparison says so. `index-components` shows them beside the components of a capability index but never judges
them. Code that combines results of several benchmarks has to use `public_harness.headline_reports`,
which refuses both by default.

## Use it

```bash
infergrade public-benchmark prepare
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark run --request-file request.json --output runs/one --resume
infergrade public-benchmark rescore --output runs/one
```

`prepare` is the only step that uses the network. It installs both locked harnesses
(about 1.2 GB, Python 3.11 to 3.13; `--harness` picks one) under `~/.cache/infergrade/harness`, or
`INFERGRADE_HARNESS_CACHE_DIR`. macOS and Linux only. A change to a dataset or scorer gets its own folder.
New preparations can reuse a verified Python environment under `packages/` when
the interpreter, package pins, lock and build settings match. Older standalone
installs still work. Keep the shared package folders while any prepared harness
links to them. An incomplete or damaged environment is never rebuilt in place.
If a file cannot be had, what was fetched stays and the next `prepare` fetches the rest. A benchmark whose own data is
there can be run meanwhile. The capability index fetches only the data of the benchmarks that it asks, so after an index
run another benchmark may still need `prepare`.

MRCR needs a 191 MB dataset that is fetched only on request:
`infergrade public-benchmark prepare --data openai_mrcr`. Give the server at least
40,960 tokens of context and allow at least 1,024 output tokens per item. The longest
item has 31,162 tokens, counted with another tokenizer than your model's. If a
conversation does not fit, llama-server refuses it and the run gets no score. **A reply
that is cut off still earns part of the score,** so check that `hit_token_cap` is 0.
That is the 12-item panel. The larger ones each fetch one file with `prepare --panel`, and Runner
refuses a context that is too small for them before it asks anything. See [MRCR](mrcr.md).

GPQA Diamond's questions are fetched only on request too, 2.3 MB:
`infergrade public-benchmark prepare --panel gpqa-diamond-198-v1`. One fetch serves all three panels.
See [GPQA Diamond](#gpqa-diamond).

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "ifbench-30-v1",
  "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 8192, "gpu_layers": 99},
  "limits": {"output_tokens_per_item": 2048, "total_output_tokens": 61440,
             "wall_seconds": 3600, "request_timeout_seconds": 600}
}
```

To use a server you already run, give `"model": {"label": "..."}` and
`"server": {"mode": "attach", "url": "http://127.0.0.1:8000/v1", "model_name": "..."}`.
Loopback only. Runner leaves that server running and labels the result
`community_observation`. On Linux with NVIDIA cards, Runner can also start [vLLM](#vllm).

Three protocols. They differ in the sampler and in the thinking switch,
`chat_template_kwargs.enable_thinking`, which two of them send with every request and the
third never sends:

| Protocol | Thinking switch sent | Sampler | `thinking.requested` in the report |
|---|---|---|---|
| `paired_v1` | `false` | Greedy, every other sampler off | `off` |
| `reference_v1` | `true` | Quoted from the model card | `on` |
| `default_v1` | None. The request holds no `chat_template_kwargs` at all | Quoted from the model card | `no_switch_sent` |

- `paired_v1` compares setups of one model.
- `reference_v1` runs a model as its makers recommend. The sampler is quoted from the
  model card at a fixed revision. Settings the card does not mention are switched off,
  not left to the server.
- `default_v1` means: no switch sent; the engine decides. It is what a chat app sends that
  says nothing about thinking, and it is not "the model's own default", because the engine
  can fill in a default before the model's template runs (see below). It takes the same
  quoted sampler and seed as `reference_v1`. A test compares the request bodies a stand-in
  server received under both: they are equal except for the switch.

```json
"protocol": "reference_v1",
"sampler": {"settings": {"temperature": 0.6, "top_p": 0.95},
            "source": "https://huggingface.co/<org>/<model>/blob/<commit>/README.md"},
"seed": 2
```

`seed` is optional: a whole number from 1 to 2147483647, or 1 if left out. Only `reference_v1` and
`default_v1` with a temperature above 0 take one. `paired_v1` draws nothing and always sends 1.

### What happens when no switch is sent

Runner does not assume it. Before the first question it asks the server to render one short
question three times: with thinking switched on, switched off, and with no switch.
`reported_server.thinking_switch` says whether on and off gave different prompts.
`reported_server.prompt_without_switch` says what the third prompt looked like:

| Value | The prompt without a switch |
|---|---|
| `same_as_on` | equals the one with thinking switched on |
| `same_as_off` | equals the one with thinking switched off |
| `differs_from_both` | equals neither |
| `template_has_no_switch` | equals both, because on and off give the same prompt |
| empty | was not rendered by this server |

Every protocol records this. What the model then did is read from its replies, as before:
`summary.items_with_reasoning` counts the replies that hold thinking, and `thinking.verdict`
sums up what the replies and the template showed. See the [limits](#limits-of-this-version) of this evidence.

**On a managed llama-server, no switch means the server's default: on, for a template that has the switch.** In the
pinned build b13368 (llama.cpp commit `7b923e60a`), the server decides once at start-up:
thinking is enabled unless it was started with `--reasoning off`, and only if the template
supports the switch (`tools/server/server-context.cpp`). `--reasoning` defaults to `auto`
(`common/arg.cpp`, `common/common.h`), Runner's launch does not pass it, and a managed server
gets no `LLAMA_ARG_*` variable from the environment. Every request starts from that value, and
of what Runner sends only `enable_thinking` changes it (`tools/server/server-common.cpp`). The
template is always given an explicit true or false (`common/chat.cpp`), so it never sees an
undefined switch and its own default is never reached. `/apply-template` goes through the same
code, so the probe shows what a chat request gets.

So on this engine, whenever `prompt_without_switch` is `same_as_on`, a `default_v1` run sends
the same prompts as a `reference_v1` run with the same sampler and seed. It is a second run of
the same setup, not a third state. The value is on disk before the first question, in `run.json`
under `attempts[-1].server.prompt_without_switch`, so such a run can be stopped before it costs
anything. Other engines, other llama.cpp builds and an attached server started with other
options can behave differently, which is why the value is recorded on every run and never assumed.
A resumed run reports the value of its last attempt.

Unknown fields are refused. There is no simulated mode.

| Exit | Meaning |
|---|---|
| 0 | The run has a score: every scheduled item was graded, or all but [a few](#items-without-a-grade). Or the regrade matched |
| 2 | Refused or failed; nothing to score |
| 3 | No score yet: stopped early, or too many items without a grade. `--resume` continues it |
| 4 | The regrade did not match |

### Items without a grade

A scheduled item can end without a grade: the harness saved no reply for it, the saved reply is a server error or is
longer than its limit, or the grader gave a real reply no grade. Until now one such item cost the whole run its score.

**A few of them now count as not right, and the run keeps its score.** That is the rule for a reply that was cut off
before its answer, applied to a reply that could not be graded.

- **How many:** at most one item in twenty (`MOST_WITHOUT_A_GRADE`, 5%), and one item on a panel of fewer than
  twenty. And never more than half the width of the score's own 95% interval, in questions. What is missing then
  moves the score by less than the choice of questions already leaves open. On 300 questions with half of them right
  that is 15. With none or nearly all right the interval is narrow and it is 1 or 2.
- **What the report says:** `summary.without_a_grade` has how many (`items`, `share`), of which kind (`kinds`), the
  limit that applied (`limit`), and `scores_if_all_were_right`: the upper bound, each score as it would be if every
  one of them had been right. The same in a sentence is in the report's `caveats`, under the name
  `items_without_a_grade`. A run in which every item has a grade has neither field.
- **The kinds:** `no_reply_saved`, `no_usable_reply` (a server error saved as a reply, or a reply longer than its
  limit), `reply_not_graded` (a real reply that the grader gave no grade), or the name that a benchmark's own reader
  gives, as [AutomationBench](automation_bench.md) does and
  [LiveCodeBench](livecodebench.md#problems-without-a-grade) for a problem that its sandbox could not grade.
- **More than that, and the run has no score.** Its last attempt ends as `too_many_items_without_a_grade`, the
  report's `no_score` says why in a sentence, and the state is `incomplete`. This is no 0%: on one machine the
  grader could not load its language data and graded none of 400 IFBench answers, which says nothing about the
  model. `--resume` has the harness grade the saved replies again, so once the cause is gone the same folder
  finishes.
- **An item that was recorded twice still leaves no score** (`an_item_was_recorded_twice`): a question that is
  graded twice is a wrong count, however few. So does a panel whose items are not the scheduled ones.
- **Not for SciCode.** Its score is of steps inside problems, so every problem still needs its grade.
- **A comparison still needs every question.** `compare` pairs each question with itself, so it refuses a run that
  counts a question without a grade as not right, and says so.
- A run with a score cannot be continued. One reply that a second try might have graded stays as it is.

### Escalating reply limits

A thinking model writes thousands of tokens before it answers, and a reply that reaches its limit first has no answer. A
fixed limit cuts different models off at different rates, so their scores are partly a measure of the limit. One 4B model
on the same 50 GPQA Diamond questions scored 48.0% with 8,192 tokens a reply (24 replies ran out), 56.0% with 16,384 (19)
and 62.0% with 32,768 (12).

A request can name a ceiling. The rule is then the same for every model:

1. Every item is asked with `limits.output_tokens_per_item`, the first limit.
2. Only the items whose reply ran out are asked again, with the limit multiplied by the factor, or with the next
   of the limits that the request lists.
3. That repeats up to the ceiling, which is always the last limit.
4. A reply that has still not ended at the ceiling stays as it is. It is not answered, the harness grades what is
   there, and the report says how many there are.

```json
"limits": {"output_tokens_per_item": 8192, "total_output_tokens": 6000000, "wall_seconds": 86400, "request_timeout_seconds": 3600},
"escalation": {"ceiling_tokens": 32768, "factor": 2}
```

| Field | Meaning |
|---|---|
| `escalation.ceiling_tokens` | The last limit: more than the first, at most 65,536 |
| `escalation.factor` | A whole number from 2 to 8, or 2 if left out. With 8,192 and a ceiling of 40,000 the limits are 8,192, 16,384, 32,768 and 40,000 |
| `escalation.limits` | In place of the factor: every limit by name, rising from the first limit to the ceiling, such as `[8192, 32768]`. A list can leave a step out. The run's identity then has `ladder` and no factor |
| `server.context_tokens` | The context for the **first** limit. Each later limit gets as much more context as it is larger, rounded up to a multiple of 256, which is what llama-server confirms |
| `limits.total_output_tokens`, `limits.wall_seconds` | For the whole run: every limit together, model loading included |
| `concurrency` | How many at once on the first limit, and the most on any later one. A later limit asks as many as the cards hold with its larger context. See below |

**Without `escalation` nothing changes**: the run, its report and its fields are as before.

**Each limit is a rung, and each rung is an ordinary run of this lane** in a folder of its own, `rungs/<limit>/`, over the
items it asks: the same unmodified harness, the same checks of server, sampler and log, and its own regrade. Nothing is
patched and no request is rewritten on its way. The run's own folder holds `report.json`, `run.json` and `rescore.json`
as always, about **each item's final reply**. The score is the harness's grade of those.

**How many at once on a later limit.** A run that asks one at a time does so on every limit. A run that asks
several at once on a server that Runner starts asks a re-ask's rung with as many as the cards hold beside the model
at that rung's context, at least one and never more than `concurrency`:

1. From the first rung's server log, what llama-server wrote while it loaded: the megabytes of its attention cache
   for each token of context (`llama_kv_cache: size = ...`) and of its model and compute buffers that are not on the
   processor.
2. From `nvidia-smi`, what the run's cards (`CUDA_VISIBLE_DEVICES`) have free now, less 3% and 512 MiB.
3. As many contexts of the rung's size as fit in what is left beside the model.
4. If the server still ends while it loads, the rung is tried with one fewer, down to one. Its folder held no reply.

Where either figure is missing (no NVIDIA card, a server that logs no cache) the rung starts with as many as the
first and step 4 finds out. Each rung's identity says what it was given (`rung.at_once`: `asked`, `used`, `because`
and the figures), so a continued rung keeps it, and the report's `rungs` have `at_once` and `at_once_chosen`. On a
server that Runner did not start, every re-ask is asked alone, as before.

**Server starts.** A larger limit needs a larger context, and llama-server takes its context when it starts, so each
rung that asks something starts the server once: at most one start for each limit, three for 8,192 to 32,768. A rung
with nothing to ask starts nothing, so a run in which no reply ran out is one start, as without escalation. Starts are
seconds to a minute each, beside rungs of minutes to hours. One server with the ceiling's context for every re-ask would
save a start or two, and would need the ceiling's memory also when no item gets that far. Not done.

**What a re-ask is, and what a run may claim.** The report says which of two things happened (`escalation.re_asks`):

| `re_asks` | Means | When |
|---|---|---|
| `continued` | Every re-asked reply is the reply that ran out, gone on with. The run's final replies are the ones a single run with the ceiling as its limit, asked one at a time, would have given | Runner started the llama-server, every rung asked one item at a time, **and** every re-asked reply was read again and begins with the reply before it |
| `asked_again` | A re-ask is another draw for that item. An item got up to one draw for each limit, and its first reply that ended counts | Several items at once on the first rung, a server that Runner did not start, or any re-asked reply that does not begin with the one before it or could not be read |
| `none` | No reply ran out, so nothing was asked again | |

- Why one at a time continues: llama-server builds a sampler for each request from the request's own seed and settings
  (`launch_slot_with_task` in `tools/server/server-context.cpp` at b13368), and the reply limit is only compared with
  the number of tokens written so far (`has_budget`). It is not part of what is drawn. Runner starts the server without a
  prompt cache, so the same question is computed the same way each time. Measured on real runs: every reply that had
  ended under a smaller limit was the same reply, byte for byte, under a larger one (57 of 57, GPQA Diamond, one at a
  time, with a fixed seed and a temperature above 0). Greedy runs (`paired_v1`) draw nothing and continue for the same reason.
- Why several at once does not: each slot has its own sampler, but the tokens of all slots are computed in one shared
  batch, and what a card computes for one reply then depends on what is beside it. That last step is not read from the
  source. The lane has seen its effect ([reply budget](reply_budget.md)): of 6 MMLU-Pro replies that had ended when two
  were asked at once, 4 were the same reply when asked alone with a larger limit. The seed still makes it likely that a
  re-ask goes on with the same reply. It is not promised, so it is not claimed.
- **Re-asking only what ran out is sound with several at once, as a rule, and is not the same measurement as a fixed
  limit.** Every item is treated by the same rule, so two models are still compared fairly. But an item's final reply
  is then the first of several draws that ended, which favours short replies a little, and no single run with one limit
  gives the same replies. Until the first real run every re-ask was asked alone, so that the tail was at least the
  reply that the model gives when it is asked alone. That cost more than it was worth: on that run the re-asks wrote
  at under half the speed of the first rung and took 31 minutes for 22 replies. Now a re-ask is asked beside others
  where the first rung was, and is a draw like the first. Ask one at a time on every rung when the run has to be
  exact.
- **The claim is never taken from the setup alone.** Each re-asked reply is read from the rung's own log and compared
  with the cut-off reply before it: the same thinking and text, as far as the earlier one got, without its last 16
  characters. `escalation.re_asks_checked` has both counts and each item has `continued`. If the setup should continue and
  a reply does not, the report's caveat `re_asks_did_not_continue` says so and the run counts as `asked_again`.

**Which benchmarks.**

| Benchmark | Escalates |
|---|---|
| GPQA Diamond, MMLU-Pro, BBEH mini, IFBench, MRCR, BFCL single-turn | Yes: one reply for each item |
| LiveCodeBench | Yes. The reply is the program. Each rung tests the programs that it holds, each in a sandbox, and an item's grade is that of its final reply. A reply that ran out is tested too, on its rung, and that grade is not used |
| tau2 retail, AutomationBench, BFCL multi-turn, SciCode | No. One item is many replies. The unmodified harness applies the limit to each of them and goes on with the conversation, so a single reply that ran out cannot be asked again with more room, and asking the whole item again would change what a cut-off reply did to the rest of it. The run keeps the fixed first limit |
| SuperGPQA, LongBench v2 documents | No. A diagnostic, and a panel whose load is measured and checked. Both keep the fixed first limit |

A request with `escalation` on a benchmark that keeps its fixed limit is run as without it. Its report has
`"escalation": {"escalates": false, "limits": [8192], "why": "..."}`, and its identity names what was asked for.
Refused: `managed_vllm`, whose runs cannot be continued, and a request that names `prompt_cache`.

**What the report adds.** The run's identity names the first limit, the factor, the ceiling and the limits
(`identity.escalation`). Each item has `reply_limit`, the limit at which its reply ended, or the ceiling with
`hit_token_cap` true if it never did; `asked_at`, every limit it was asked with; and `continued`. The section `escalation` has:

| Field | Meaning |
|---|---|
| `limits` | The limit of each rung |
| `re_asks`, `re_asks_expected`, `re_asks_why`, `re_asks_checked` | See above |
| `rungs` | For each limit: `state` (`complete`, `incomplete`, `not_asked_yet`, or `not_needed` if nothing ran out before it), the context and how many at once, how many items it `asked`, how many `ended` there and `ran_out`, its `output_tokens`, `generation_seconds`, `wall_seconds` and `server_starts`, and `scores_up_to_here`: what the run would have scored had it stopped after this rung |
| `not_ended_at_the_ceiling` | Items whose reply ran out at the ceiling too. Also `summary.hit_token_cap`, and the caveat `replies_not_ended_at_the_ceiling` |
| `output_tokens`, `generation_seconds`, `wall_seconds`, `server_starts` | Over every rung: what the run cost |
| `output_tokens_asked_again` | Of those tokens, the ones of replies that ran out and were asked again |

`summary` and `observed` are about final replies. So `summary.output_tokens` is what the final replies hold, and
`escalation.output_tokens` is what was generated to get them.

**What it costs.** A reply that ran out is written again from its first token: the unmodified harness can only ask its
question again. With a factor of 2, a reply that ends on a later rung costs less than three times its own length in
all, and one that never ends costs every limit added up, 57,344 tokens for 8,192 to 32,768. On the ladder above, 8,192 to 32,768 on 50
questions asks 50, then 24, then 19, starts the server three times, and writes 24 × 8,192 + 19 × 16,384 = 507,904 tokens
that are then written again, beside the 12 × 32,768 = 393,216 of the replies that never ended. **One at a time, a single
run with the ceiling as its limit gives the same final replies and the same score without those 507,904 tokens.** What
escalating buys is this: the first rung can ask several at once in a small context, where a run with the ceiling as
its limit needs the ceiling's context in every slot; and one run shows the score at every limit (`scores_up_to_here`),
which a single run only shows as far as its token counts allow.

**Stopping and going on.** `--resume` continues inside the rung that was stopped, or with the next rung, and asks no
saved reply again. A run that reached `limits.wall_seconds` or `limits.total_output_tokens` ends `incomplete`, with
`escalation.stopped_by`, and with the replies of its complete rungs. It can be continued with a larger budget: those
two limits are the only settings that a `--resume` may change. A budget that is used up starts no server.
The ceiling is the stop for one reply, and the two budgets are the stop for a run.

**Regrading.** `rescore` first works the report out again from the rungs' folders and refuses one that says anything
else. Then it regrades every rung as it regrades any run. `rescore.json` compares the grades of final replies only: another
grade for a reply that was then asked again changes no score.

**Not yet.** `compare`, `check-curve`, `index-components` and [setup effects](setup_effects.md) refuse an
escalated run, and a single rung of one: their checks know one limit and one server for a run.

**One real model has been asked this way,** with every re-ask alone: 50 GPQA Diamond questions, a 4B model on one
RTX 4090, 22 replies ran out at 8,192 and 18 of those at 16,384. Re-asks with several at once, the memory estimate
and a listed ladder have run only in the tests. The tests use a stand-in server whose replies depend on the limit as a
model's do. With it, the real, pinned harnesses ran whole escalated runs (`test_public_harness_escalate.py`, opt-in):
GPQA Diamond's 50 through Inspect, stopped inside the second rung, continued and regraded; MMLU-Pro's 28 with two at
once and a stand-in that draws another reply each time; IFBench's 30 through EvalScope, with the authors' scorer on
the final replies. LiveCodeBench ran two rungs with its real harness and its sandbox on 25 December 2026, with a 3B
model on an RTX 4090. BBEH mini, MRCR and BFCL single-turn have not run a rung with their real harness. What a real
llama-server does with a re-ask on NVIDIA cards at a temperature above 0 is known from the ladder above, where every
limit was a run of its own, and not yet from a run made this way.

### Scoring versions

Results of several runs of one setup are [pooled](capability_index_batches.md) only if they were asked, produced and
graded the same way. `identity.runner.lane_sha256`, the digest of the lane's code, says which code exactly made a run. It
changes with every fix, so pools keyed on it would never grow. Beside it every run's identity now has
`identity.runner.scoring_version`: a whole number for the run's benchmark, kept by hand in
`python/runner-core/src/infergrade/public_harness_scoring.py`, with one line for each benchmark that says what its
current version covers.

**Raise a benchmark's version with any change that could alter one of its questions, one of its grades, or how a reply
to it is produced.** Another harness version, dataset or scorer pin. Another prompt, option or environment setting
handed to the harness. A change to what is sent with a request. A change to which replies count as answered, cut off
or without a grade, or to how a score is added up. A change that only reads, checks, reports or refuses more leaves it
alone. **When unsure, raise it.** Change the line's words with the number. A new benchmark starts at 1, and a test
fails while a benchmark that the lane knows has none.

What a version does not cover, because the identity names it by itself: the model, sampler and seed, the reply limit and
`escalation`, the context, the server's build and the panel's questions. Pools key on the version and on those.
`compare` and setup effects still require the same `lane_sha256` on both sides, as before. Every benchmark is at
version 1, which means the lane as it is at the commit that added the versions.

## What is checked

- **Same questions.** A panel is a list of item ids chosen by a written rule
  before any model ran. Every saved reply must carry the pinned item's id and its
  question, and each grade must be for the saved reply. For Inspect panels the
  message sent must equal, byte for byte, what plain Inspect sends for that item.
- **Same harness.** On each run every file of EvalScope, inspect-ai and inspect-evals is
  compared with a pinned copy of the published package's file list, and the authors' scorer and data with fixed
  digests. Other dependencies are digest-checked when downloaded, not on each run.
- **Same requests.** A test compares all 30 request bodies with a plain EvalScope
  call that loads the dataset itself. They are identical.
- **Settings that took effect.** A managed server must confirm its context size,
  its chat template and its GPU layers in this attempt, or no question is asked.
  If the request names [KV cache types](kv_cache_precision.md), the server's log must
  show those too, with flash attention on.
- **One server per run.** An attached server is checked before and after each attempt.
  If the two differ, the run never gets a score. A resume is refused if the server's build, model, chat
  template, context, slots or GPU layers changed, or if it does not report them.
  vLLM does not, so an interrupted run against an attached vLLM server has to start
  again in a new folder.
- **Real replies only.** EvalScope stores some server errors as if they were
  replies. An item counts only if the model finished it, with a token count inside
  the cap.
- **A logged generation per reply.** For a managed server, each saved reply needs
  its own generation of the same token length in the server's log, over all
  attempts. An attached server offers no such proof.
- **Plain greedy sampling.** Model files can carry their own sampling defaults, which
  llama-server applies to anything a request leaves out. LFM3, for example, brings
  a repetition penalty of 1.1. The paired protocol switches these off by name and
  fixes the sampler order. A managed run gets no score unless the server's log shows
  the same settings and greedy selection. It stops after two replies if they differ.
- **One outcome per item.** Missing, repeated and failed items are counted over
  all scheduled items. A score needs a grade for every item, or for all but
  [a few](#items-without-a-grade), which count as not right and are named.
- **Limits.** Output tokens, total tokens and wall time, including model loading,
  earlier attempts and killed ones. The total-token limit is checked after each
  reply, so one reply can pass it; that run gets no score.
- **How long a server may be silent.** `request_timeout_seconds` (5 to 7200) is how long the harness waits for the next bytes
  of a reply. If none come in that time, it gives up on the request, and an item that stays without a reply leaves the run without a score. This is no
  limit on how long a reply or an item takes: each piece that arrives starts the time again, and the harness can ask again.
  Only a server that sends nothing before the reply is finished is held to it for the whole reply. So the setting does not show that each reply came within
  that time. Only `wall_seconds` limits the run. On Inspect panels made before this was fixed, Inspect
  waited 1800 seconds for the next bytes, whatever the request said.
- **The reply limit's name.** Inspect takes a model name with an "o" before a digit, such as `olmo3`, or with `gpt-5`, for
  an OpenAI reasoning model. It then sends `max_completion_tokens` instead of `max_tokens`. The code of llama-server and of vLLM
  reads both. Another attached server may not, and then a reply can pass the limit. Such a run gets no score.
- **A calm machine.** On macOS a run starts only at normal memory pressure, and
  stops at critical pressure. No run starts beside another benchmark. A managed run
  also refuses to start beside another local model server. An attached run cannot
  tell which server is being measured, so other servers are your responsibility.
  The [capability index run](capability_index_run.md) can start a run beside another one that holds
  other cards (`--share-machine`). Its scores stand, and its times are no timing evidence.

`rescore` grades the saved replies again without a model server. First it reads every reply's
length, time, ending, thinking and grade from the saved logs again, and refuses a report that says
anything else. The report must also be what the run left in its folder: the same settings and attempts as in
`run.json`, a last attempt that finished, and clear about who started the server. For managed vLLM everything
that the report says about the server is worked out again from the saved log, replies and settings.
For managed llama.cpp the saved server log is read again too: each attempt must say what its own part of the
log says, and the log must show every reply, at its length and under the requested sampler. A run from before
`run.json` kept the place where each attempt begins is checked on the sum of its attempts.
The answers to grade against always come from the pinned dataset. For IFBench the harness reads the rules to check from the
run's folder, so Runner first compares them with the pinned ones and refuses any other.
This finds a report that does not fit its own folder. It is no proof of where the folder came from:
someone who changes every file to fit is not found out.

If Runner was killed in the moment between writing the report and `run.json`, `rescore` refuses and says so.
Continue the run with `--resume`. A run on managed vLLM cannot be resumed and has to be made again.

**A regrade that ends without grades says which of two things happened.** `rescore` raises `RescoreError`, and its
`kind` is one of two words:

| `kind` | Means | For a score |
|---|---|---|
| `report_contradicts_its_saved_files` | A saved log changed since the run, the report does not say what its logs say, its attempts are not those of `run.json`, the server's log does not show its replies, or the regrade did not see the saved replies | The number is in doubt |
| `could_not_run` | The harness is not prepared or is another one, the panel's data is missing, the regrade ran out of time or the harness failed, another version of the lane made the run, or some items could not be graded again | Nothing is known against the number. It is not verified |

- A report that this version reads differently from its logs contradicts them only if this version of the lane also
  made the run (`identity.runner.lane_sha256`). Otherwise the kind is `could_not_run`.
- `rescore` leaves the kind and the reason in the run's folder as `rescore-failed.json`, with the digests of the
  report it was about, and removes the file when a regrade ends with grades. `public_harness.failed_regrade` reads
  it for exactly one report. So commands that read folders and ask no harness can tell the two apart.
- **An item that the harness cannot grade again** does not cost the others their regrade. If the others get the
  same grades, the regrade ends as `could_not_run` with the item's name and reason, writes no `rescore.json`, and
  keeps what it found under `partial` in the note. If another item's grade differs, that is the finding:
  `rescore.json` says so and lists the items left out under `not_regradable`.
- An item that the run gave no grade has none to compare. `rescore.json` then has `without_a_grade`, with how many
  there were and how many of them the regrade could grade. One that the regrade could not grade either is no reason
  for `could_not_run`.

- **IFBench:** by the harness, and by the benchmark authors' own code at a pinned
  commit. EvalScope carries its own version of the IFBench scorer, so agreement is
  worth checking.
- **SuperGPQA:** by the harness only, and its answer reader has a serious weakness. It
  reads the last line first, and takes a line that starts with the word "I" or "A" as
  that choice. So a correct `ANSWER: C` followed by "I hope this helps!" is scored as I.
  In a test with 26 correct replies, adding that line left 1 correct. Nothing in the
  report flags it. Use this panel as a diagnostic only, and never to compare models
  that differ in how they end a reply.
- **MRCR:** by the harness only. The score is how closely the reply matches the hidden
  passage, from 0 to 1, so the report gives a mean and no pass count. EvalScope ignores
  blank space before the required opening code, which OpenAI's own script does not.
  `scripts/mrcr_upstream.py regrade` grades a finished run again with OpenAI's function.
- **Inspect panels:** the whole upstream task runs again against a loopback stub that
  can only repeat saved replies to exactly the same questions. A changed question
  would get no answer, so this also checks the questions. No separate authors' scorer
  is pinned, and the report says so.

This proves the grading of the saved text, not where the text came from.

An item the model left unanswered counts as wrong, as in both harnesses.

## GPQA Diamond

198 questions in biology, chemistry and physics, each with four answers to choose from. They were written and
checked by people who have a doctorate in the field or are working towards one. There are three panels: all 198 in
one fixed order, and the first 50 and the first 100 of that order. So a longer run asks everything a shorter one
asked, and a result on 50 can be firmed up later without starting again from other questions. 19 of the 198 are
biology, 93 chemistry and 86 physics; the 50 hold 4, 24 and 22, the 100 hold 10, 45 and 45.

```bash
infergrade public-benchmark prepare --panel gpqa-diamond-198-v1
```

**Where the questions come from.** The authors ask that the questions are not shown in plain text online, so that
they do not end up in the text that models are trained on. Their dataset on Hugging Face can only be had with an
account, after agreeing to that. They publish the same files in their own repository as well, in an archive with a
password, and their README gives the password. Runner fetches that archive from the authors' repository at a fixed
commit and checks its digest. It needs no account, login or key. The licence is CC BY 4.0.

Left to itself, the pinned inspect-evals task downloads the questions from a plain copy that OpenAI hosts for its
own evaluation code. It accepts only a file with the digest that it carries. The file in the authors' archive has
exactly that digest. For each run Runner takes the file out of the archive and puts it where the task looks. The
unchanged task accepts it and downloads nothing, and the run has no network to download with. EvalScope has a GPQA
Diamond benchmark as well. It reads a plain copy on ModelScope, which others than the authors made in another file
format, so this lane does not use it.

The panels in this repository hold each question's id and two digests, and no question or answer. A run's `private/`
folder holds the questions and the replies, as it does for every panel, and here also the file of questions as the
harness read it (`private/inspect_evals/gpqa/gpqa_diamond.csv`). Keep them off the web.

**How it is asked and graded.**

- **Once each.** inspect-evals asks every question four times and averages, unless it is told otherwise. Runner
  tells it to ask once, with the harness's own setting for that (`INSPECT_EVAL_EPOCHS`, the same as `--epochs 1`),
  because this lane counts one reply for each question. A published score can be the average of several askings.
- **With the harness's own prompt:** think step by step, then end with a line `ANSWER:` and a letter. No worked examples.
- **Answers in a fixed order.** The published file lists the right answer first, so the harness shuffles the four
  answers of each question. It does so with a fixed seed of its own, 42, and the order is the same in every run.
  The panel pins every question together with its answers in that order and with the text that is sent, so a run in
  any other order is refused. In this order the right answer is A 45 times, B 49, C 49 and D 55.
- **Guessing scores 25%** on each panel, as every question offers four answers. A model that always gives the same
  letter scores between 16% and 30% on the first 50, depending on the letter, between 23% and 27% on the first 100,
  and between 22.7% and 27.8% on all 198. Two questions list one wrong answer twice, as published.
- **Graded by the harness's reader,** the one that also reads MMLU-Pro's replies: the last line that says `ANSWER:`
  and a letter counts. A reply that is cut off before that line has no answer and is wrong, so check `hit_token_cap`.
  Regrading works as for the other Inspect panels, and no separate authors' scorer is pinned.
- Several questions can be asked at once, as on the other panels of single questions.

## vLLM

**State:** built and tested with stand-ins for Docker, the cards and the server. No NVIDIA card and no
real vLLM has run it yet, so there is no CUDA result.

This asks the same questions on the same pinned container that
[`endpoint-performance`](endpoint_performance.md#vllm) times, started with the same command. So the
quality of a vLLM setup can be checked at the setting and load that its speed was measured at. Image, model files,
machine needs, options and names of failures are described there. Take `model` and `server` from the speed run's request:

```json
"protocol": "paired_v1",
"model": {"label": "my-model", "repository": "ORG/MODEL", "revision": "<commit>",
          "folder": "/models/my-model", "files": {"config.json": "<sha256>", "model.safetensors": "<sha256>"}},
"server": {"mode": "managed_vllm", "cards": [0], "format": "bfloat16", "context_tokens": 49152,
           "max_sessions": 4, "memory_share": 0.9, "prefix_caching": false},
"concurrency": 4
```

`concurrency` is the number of questions asked at once, 1 to 16. [Document panels](document_questions.md) measure and
check that load. IFBench, MMLU-Pro, BBEH mini, GPQA Diamond, SuperGPQA and LiveCodeBench in a sandbox also take it, on llama.cpp too, only to save time: it is
handed to the harness's own option (`--eval-batch-size`, `--max-connections`), the server gets as many slots with the
full context each, and nothing about the load is checked. Replies are then not reproducible from the seed. A request
that names no `concurrency` is unchanged. Every other panel asks one question at a time.

`server.sampling_on_card: true`, for a managed `llama-server`, starts it with `--backend-sampling`: it then samples on
the graphics card where it can, with the same settings, which saves time with many questions at once. The report's
`sampling` says where it ran and why, from the server's log. A server that does not start with the option is started
without it, and the run keeps its score. Requests with a grammar, as those that offer tools, are sampled on the processor.

`model_code` is for [LiveCodeBench](livecodebench.md) panels only, and can only be `runs_in_a_sandbox`. They are refused without it, and every other panel is refused with it.

**Two protocols:** `paired_v1`, and `reference_v1` as the [capability index](capability_index_run.md#another-engine-vllm) asks it, with thinking on and the
sampler from the model's card. Name a `reasoning_parser` for the second, or vLLM leaves the thinking in the answer.
LiveCodeBench runs too: the IDs of its replies are those that its relay passed on to the pass that asked. `compare` takes `paired_v1` runs only.

**Refused before anything starts:** `default_v1`, SciCode, BFCL, tau2 and AutomationBench, a temperature between 0 and 0.01, which vLLM would raise,
a `top_p` of 0, fewer `max_sessions` than `concurrency`, less context than 2,048 tokens plus one reply (for documents, than the longest one plus a reply),
and a `prefix_caching` that differs from `prompt_cache`, because vLLM decides about reuse when it starts.

**What the report adds.** `operating_point` has one line for each of model, weight format, engine build, image, chat
template, cards, context, KV cache precision, sessions, batch size and prefix caching:

| `state` | Meaning |
|---|---|
| `confirmed` | The server shows what was requested |
| `observed` | Nothing was requested; this is what the server shows |
| `unknown` | Nothing shows it. `observed` is null and is never filled in from the request |
| `differs` | Not as requested. Such a server is refused before the first question |

`source` says where it was read. The KV cache precision is usually `unknown`: vLLM says `auto`, which is a rule and
not a precision. `sessions` rests on the options as the server read them. The model line shows the folder the server read,
beside the digest of the weights Runner found there before the start.

**What a score needs.** All settings are read again after the last question and must be the same. Docker must confirm that
the container is gone. And the container's whole log and token counter must fit the saved replies exactly:

- **Sampler.** vLLM logs 24 settings for each request. All must be the expected ones for the requested sampler, plain greedy under `paired_v1`, with the full
  reply limit. Any other value, a missing setting or one that Runner does not know gives `server_used_another_sampler`.
- **Requests and tokens.** The server belongs to this run, so there must be one request per reply, and as many counted
  tokens as the replies hold together. More gives `server_logged_more_than_this_run`, fewer
  `server_log_does_not_account_for_every_reply`. A question that the harness had to ask twice also leaves too many, so
  such a run gets no score.
- **Origin.** vLLM returns the ID that it logs. The IDs of the saved replies and of the logged requests must be the same
  ones, each once, in any order, or the outcome is `replies_are_not_from_this_server`. Every reply must name the served
  model (`replies_name_another_model`). A missing ID or model name gives `replies_do_not_say_where_they_came_from`.
  EvalScope and Inspect both save the two fields, and a harness that is not known to is refused before the start.

Without a score the replies stay in the report, and `accounting` shows both sides of the count, how many saved IDs are
in the log and one digest over them. The IDs themselves stay in the private folder. After the first two replies Runner
looks at the sampler once, only to stop a wrong run early. Passing that proves nothing.

**What the server does not show**, listed in `accounting` too: the length of each single reply, which llama-server
does log; the question of each request, so an ID ties a reply to this server and not to its question; `logit_bias`,
`allowed_token_ids`, `repetition_detection` and `trace_decode_token_ids`, which vLLM accepts but does not log and
Runner never asks for; and the end tokens that vLLM adds from the model's own files after it has logged the request.

vLLM can log each reply with its ID (`--enable-log-outputs`), and the number of its tokens only in its debug log. Runner uses
neither, because the container is started exactly as for a speed run. So tokens are compared in total, not per reply.

**The load** of a document run is read from vLLM's log, where Runner has it write once per second how many requests are
running. `most_at_once` is therefore a sample: it can miss a very short peak. Requests that wait for memory do not count. The log has to
show exactly the requested load, also if `max_sessions` allows more. Less gives no score (`load_was_not_reached`), and
neither does more (`server_did_more_at_once_than_asked`), because then the server did other work too. `rescore` checks this again
and refuses a document report that does not state its load.

**Stopping.** The container is removed after the run, after Ctrl-C at any point, when Runner is killed, and after a refusal.
`server_removed` is Docker's confirmation. A stopped run keeps its replies but **cannot be resumed**: vLLM's counters
start again with each container, so they could not account for the earlier replies. Choose a new folder.

**Not yet:** `check-load`, `check-curve`, `index-components` and the [experimental worker](experimental_worker.md) refuse these runs. `rescore` takes them, and
`compare` takes [two of them](#two-weight-formats-on-vllm).

## Compare two runs

```bash
infergrade public-benchmark compare --comparator runs/q8 --candidate runs/q4 --margin 0.03 --repeat runs/q4-again
```

Every run must be finished. The command asks no model and grades nothing. It recomputes the totals from
the items and refuses a report that does not add up.

**The regrade.** A regrade holds a digest of the report it is about. If the run's folder has a regrade of this very
report, it has to agree, or the pair is refused. So is a run whose regrade found that the report contradicts its
saved files. A regrade that has not run, that is of another report, or that could not be done is a caveat: the
run is compared, and `caveats` names it with the reason (`regrade_missing`, `regrade_of_another_report`,
`regrade_could_not_run`).
Choose the margin, the loss you accept, before the runs. For several planned claims,
divide the error rate: `--alpha 0.01` for five.

The comparator, such as Q8, is what the candidate is measured against. It is not the
truth: nothing here says how the full-precision model would answer, and a difference can
be an improvement.

For llama.cpp it **refuses** two runs that differ in anything but the model file: panel, protocol,
limits, seed, server file and settings, harness, Runner's lane code, or what the server
reported about its build, chat template, context and GPU layers. It does not know whether both ran
on the same machine, so make sure of that yourself.

One other pair is taken: two runs of **one** model file that name different
[KV cache types](kv_cache_precision.md) and differ in nothing else. The output then says
`"differs_in": "kv_cache"`. A pair that differs in the file and in the types is refused.

### Two weight formats on vLLM

Two runs on [Runner's vLLM container](#vllm) answer the question whether, for example, an AWQ folder does as well as the bfloat16
one it was made from. `compare` takes them if **only the model folder and `server.format` differ**. Everything else has to be the same: image, card numbers,
names and driver, context, sessions, memory share, prefix caching, limits, harness and Runner's code, and what the servers reported about their build, chat
template, context, sessions and tokens per batch. Each report must also agree with its request, with the pinned container and with itself: every setting that Runner
asks for has to be there with its value, and the server after the last question has to be the one from before the first.
If both sides have the same files and the same format, vLLM must also have loaded them the same way: architecture, weight method, number type and cache type. So a
repeat on a server that computed in another type is refused and never passes as noise.
A run from before Runner recorded the number type (`computes_in`) can still be regraded, but not compared.

A model folder is more than its weights. So the output has a `vllm` section:

| Field | Meaning |
|---|---|
| `same_on_both` | What both servers reported and what had to be equal. Null means that neither showed it |
| `weights` | For each side: the format, how the model's own `config.json` describes it, the number type vLLM computes in, and the one it says for the KV cache. With `auto` it does not say which. For a quantized model the folder chooses the type, so this is part of what is compared |
| `model_files_that_differ` | Also files besides the weights, such as another tokenizer or other end tokens. A note names them, because a difference in answers can then come from them |
| `prompts_with_another_token_count` | If it is not 0, the two models did not read the same input. Null if a count is missing |
| `preemptions` | How often vLLM threw out a running request and started it over |

None of these changes a verdict: the comparison is about the two folders as they are. vLLM does not promise the same reply twice, so use `--repeat`.

**Refused:** a run on llama.cpp against one on vLLM, one card against two, or another image. There the whole setup differs, and this comparison could not say what a
difference comes from. Nobody has run this on a real container or card yet. The tests use a stand-in for both.

### What was found

Each question lands in one of four groups: both right, both wrong, gained or lost. So an
equal total cannot hide changed answers. `outcome` sums them up, the same way in both
directions, from the interval of candidate minus comparator (95% unless you set `--alpha`):

| `outcome` | Meaning |
|---|---|
| `improvement_detected`, `loss_detected` | The whole interval is on one side of zero. `change_detected` says the same as `gain` or `loss` |
| `equivalent_within_margin` | The whole interval is within the margin, and includes zero |
| `unresolved` | None of these |
| `withheld` | Not judged, because the number itself would be in doubt: a server that Runner did not start, two seeds with the same replies, or over 10% of a side's replies cut off **and** an answer that changes with how they are counted |

**What is said beside a result and takes nothing away.** `caveats` lists, for each side, with a name, the count and
a sentence:

| Caveat | When |
|---|---|
| `replies_cut_off` | Over 10% of the side's replies were cut off. The result stands if it is the same as graded, with every cut-off reply counted as lost, and with every one counted as won. If not, it is withheld, `budget_label` says so, and `cut_off_check` shows what each of the three gives |
| `replies_empty` | Over 10% of the side's replies were empty. An empty reply that ended by itself is the model's answer, and its grade stands |
| `thinking_although_switched_off` | Thinking was switched off, and over 2% of the replies hold some |
| `no_thinking_although_switched_on` | Thinking was switched on, and no reply holds any |
| `regrade_missing`, `regrade_of_another_report`, `regrade_could_not_run` | See above |

At 10% of replies cut off and below, nothing changed: a result that the cut-off replies could decide is marked
`budget_specific` and not withheld.

**In practice many cut-off replies still withhold most results.** Counting them as lost or as won moves the
difference by up to their share, so the three ways agree only where the difference is larger than that. On a
real ladder with 16% to 37% of MMLU-Pro replies cut off at 2,048 tokens, none of three comparisons agreed. Such
runs need more room, not another rule.

`public-benchmark compare` and [setup effects](setup_effects.md) ask for these rules. Code that calls
`public_harness_compare.compare` without `with_caveats`, as the planned comparison and the index rules do, gets the
earlier ones: every entry above withholds the verdict and is listed in `weak_spots`.

A `default_v1` run asked for nothing about thinking, so nothing its replies hold can contradict
the request: neither thinking rule applies to it. How many replies hold thinking is shown and is
never a reason to withhold or a judgement of quality. Every other reason applies as before.
A `default_v1` run is never compared with a run of another protocol, even where the engine made
both send the same prompts. A managed `default_v1` run is refused if its report lacks
`prompt_without_switch`, because the state it ran in was then not established. Two `default_v1`
runs are refused if the values differ, also if only one of them has a value.

Found is not the same as important. `larger_than_margin` is true if the whole interval lies
beyond the margin, false if all of it lies within, and empty if neither is certain. An
interval from -2.8 to -0.4 points is a real loss **and** within a 3-point margin. An
improvement is not a claim until new questions confirm it.

`verdict` answers the narrower question "is damage ruled out?":

| `verdict` | The interval |
|---|---|
| `no_damage_beyond_margin` | Lies entirely above minus the margin |
| `damage_beyond_margin` | Lies entirely below minus the margin |
| `unresolved` | Neither. `items_to_clear` estimates how many questions it would take to rule out damage, and `items_for_equivalence` how many for `outcome` |

So an interval from -1 to 5 points rules out damage, while `outcome` is `unresolved`.

"No damage" also needs a low-bit control that does show a loss, and a repeat. The command
does not check the control, and a withheld run cannot serve as one. `passed` shows what each
run got right, so that two runs near zero are not mistaken for two good ones. Use one Runner
version for all runs you compare; `analysis` records which code made the comparison. The
method and its limits are in [paired difference](paired_difference.md).

### The reply limit

A reply is **cut off** (`hit_token_cap`) when the server says it stopped the reply at the
limit: the finish reason is `max_tokens`. A reply that ended by itself (`stop`) is whole,
also when it is exactly as long as the limit. Only when the server gives no usable finish
reason does the length decide, and then reaching the limit counts as cut off. Such a reply
is not graded in any case, and neither is one longer than its limit, because then the
limit was ignored.

A reply that was cut off might have ended differently with more room. So every result is
worked out three times: as graded, with every question that was cut off in either run
counted as lost, and with all of them counted as won. If `outcome`, `larger_than_margin`,
`verdict` or `change_detected` is not the same all three times, `budget_specific` is true and
`budget_label` names the limit it holds for. `cut_off_check` shows all three.

### Time and length

Every report has an `observed` section, and the comparison shows it for both sides.

- **Seconds and output tokens per question:** median, 95th percentile (nearest rank),
  longest and total. A missing value is counted, ranks as the largest and leaves no total.
- **Per correct and finished answer:** all time or tokens spent, also on wrong answers,
  divided by the answers that were correct and finished. Empty if there were none. Cut-off
  and empty replies are never finished. It depends on the reply limit: a higher one lets
  hopeless replies run longer.
- **On time:** the share of all scheduled questions that were correct and finished within
  10, 30, 60, 120 and 240 seconds.
- `side_by_side` has the ratios, question by question, and is empty if any value is missing.

These times are **indicative**. They come from quality runs, on a machine that other
programs may have used. Use `endpoint-performance` to measure speed. Tokens carry over to
other machines, but only compare them between files of one model.

BFCL multi-turn conversations, tau2 conversations, AutomationBench tasks and SciCode problems span multiple replies. Their time and token
totals cover the whole item. The token cap applies to each reply, so these reports
leave the per-item limit and token curve null and record the per-reply limit.
`check-curve` refuses these panels. SciCode step counts have no binary success label.
Step changes stay grouped by problem across all seeds. In these comparisons, `items`
counts distinct problems or conversations and `items_per_side` includes each seed.
`reply_counts` counts individual replies on each side. `replies_per_side` is null if
the counts differ or are unknown. A changed hash identifies a changed item. The number of
changed replies within it is unknown. BFCL multi-turn timing uses elapsed conversation time
including tool calls, and tau2 timing also includes the customer's replies. SciCode uses
cumulative model response time and reports elapsed problem time separately.

`correct_and_finished_within_tokens` is the completion curve of that one run: the share of all
questions that were correct and finished in fewer than N tokens. It stops at the run's own
limit. A reply that ended by itself at exactly N tokens is whole at a limit of N, but it is
not among the replies that finished in fewer than N, so each point can be too low by those
replies and never too high. It is not the score a cut-off reply would get. To see whether one point of such a curve
holds, run the same setup with that number of tokens as its limit and compare the two question by question:

```bash
infergrade public-benchmark check-curve --longer runs/q4-8k --shorter runs/q4-4k
```

`holds_at_the_shorter_limit` is about that one limit, here 4,096 tokens, and so is `beyond_these_questions`. The table shows lower points too, with the number of questions
that differ at each. They are worked out from both runs, so a difference there means that replies got longer or shorter from one run to the other. Agreement there
does **not** show what a run with such a limit would do. To know that, run it.

### A repeat

`--repeat` takes a second run of the comparator's or the candidate's setup. It shows how
many answers, replies and seconds change when nothing was changed. Any other setup is refused.
Look at the direction too, not only at how many answers changed: noise goes both ways. So 0
gained and 12 lost is a loss, also beside a repeat with 6 gained and 6 lost.

`shows` says what the repeat turned out to be. With greedy sampling or the same seed it
shows whether the setup repeats itself. With another seed it shows how much another draw
changes. If another seed changed no reply, the seed had no effect, and the share of changed
answers stays empty.

### Several seeds

A `reference_v1` or `default_v1` run draws its answers at random. One seed for each file is a fair test, but
needs more questions. If the panel is too small for that, run every file with the same few
seeds and give one folder for each:

```bash
infergrade public-benchmark compare --margin 0.03 \
  --comparator runs/q8-seed1 runs/q8-seed2 --candidate runs/q4-seed1 runs/q4-seed2
```

Answers are paired by question and seed. Whole questions are resampled, so three draws
of one question never count as three questions.

Questions needed for an 80% chance of "equivalent within the margin", if the candidate
really answers like the comparator:

| Margin | Changed by another draw | 1 seed | 2 seeds | 3 seeds | 5 seeds |
|---|---|---|---|---|---|
| 3 points | 10% | 1,168 | 690 | 460 | 276 |
| 3 points | 20% | 2,335 | 1,380 | 920 | 552 |
| 3 points | 30% | 3,503 | 2,069 | 1,380 | 828 |
| 5 points | 10% | 421 | 249 | 200 | 200 |
| 5 points | 20% | 841 | 497 | 331 | 200 |
| 5 points | 30% | 1,261 | 745 | 497 | 298 |

- The second column is `changed_share_in_repeat`, from a repeat with another seed. Measure it first.
- The sizes are `items_to_clear(changed / seeds, margin, alpha, power=0.9)`, with half the
  error rate for several seeds, as `compare_groups` uses, and never fewer than 200. Below
  that the estimate is too low: at 100 questions the simulated chance was 67%.
- How it was checked: at least 100 simulated comparisons for every cell. The chance was 73 to 82%, and
  85 and 98% in the two cells raised most, 5 points and 10% with 3 and 5 seeds.
- **Seeds do not rescue a small panel.** At a 3-point margin, fewer than 125 questions can miss a rare
  collapse, however often the same ones are asked again. What counts is questions, not draws.
- With several seeds and fewer than 10 changed questions there is no interval, so the answer is
  `unresolved`, even where one seed could have settled it.
- **Seeds save questions, not time.** Two or more seeds take about 18% more replies in all
  than one seed with more questions.
- This is the best case. If the change also moves 3% of the questions for good, more seeds
  do not help with that part: at 3 points and 20%, 3 seeds then need 1,334 questions, not 920.
- "No damage" alone needs about a quarter fewer.

### Changed in version 2 of the comparison

`reference` is called `comparator` in the output. `--comparator` replaces `--reference`, which
still works. `identity_sha256` now lists each side's runs. The other fields of version 1
keep their names and meaning, and the rest is new. Reports made before `observed` was added
can still be compared: the same numbers are worked out from their items. A report that
lacks what this needs is refused.

Still version 2: a comparison of runs that name [KV cache types](kv_cache_precision.md)
adds `differs_in` and `kv_cache`. No other comparison has them. Likewise only a comparison of two runs on Runner's vLLM container has `vllm`. `items_for_equivalence` and
`method_check`, which gives the error rates of the method for this number of questions, are
additions too. Nothing else changed.

## SciCode

65 research problems, each split into 1 to 15 steps. The model writes one Python function per
step and sees its own earlier answers. The harness then runs the code against the authors'
stored results. **This panel needs Docker**, for the run and for `rescore`.

```bash
infergrade public-benchmark prepare --harness inspect --scicode
```

That fetches 1 GB of test data and builds a container on your machine. Nothing is uploaded.

The model's code runs in that container and nowhere else. Inspect takes a continued run's container from its saved
log, so `run --resume` first reads that log. If it names no container or another one, the run is refused before
anything starts, and its folder stays as it is.

**What is scored, and why**

- **Scientific background is on.** Each question carries the scientists' own background text, where they wrote
  one: 83 of the 291 steps have none, 6 of the 23 in the small panel. The authors say this makes the test more about
  coding and following instructions. Widely used scores, such as those of Artificial Analysis, were made with it.
  It is the harness's own option (`provide_scientific_background`). It changes only the wording of the questions.
  It is part of a run's identity and is shown beside each score.
- **Scores without background are not comparable.** In the authors' paper every model scored lower without it. Their
  leaderboard does not say which it used. We infer background off, because it shows the same figures as the paper's
  table for that setup, which the authors call standard. Scores with background are closer, but Artificial
  Analysis uses the authors' prompt, which is not this harness's prompt.
- **The headline is `subproblems`, the share of steps passed.** `main_problem`, where every step
  has to pass, is always shown beside it. The authors rank by the second. With background, the best model in
  their paper solved 12.3% of the problems and 35.4% of the steps, and the weakest one problem in 65. So for small local models only the steps can show a difference.
- **Earlier thinking is not sent again.** A problem is one conversation. By the harness's default every step would
  send the model all its thinking of the steps before, and a model that thinks 10,000 tokens a step outgrows any
  context after a few steps: the server then refuses the request and the problem has no grade. Runner sets the
  harness's own option `--reasoning-history none`, so a step gets every earlier question and the model's earlier
  answers without the thinking, as chat templates do for earlier turns. It is part of a run's identity
  (`harness.generate`), and a log made without it is refused. It changes nothing for a model that does not think.
  tau2 sends earlier thinking back, which is the harness's own default. SciCode does not, because its context would not hold it.
- **Whole problems are resampled, never steps,** because steps build on each other. The report
  gives an interval from 10 problems with a passed step, so never for the 6. `compare` pairs the steps
  and follows the same rule. A passed step never counts as a solved problem.

**The panels.** `scicode-6-v1` is for measuring time and cost, not for comparing models.
`scicode-59-v1` holds every other problem and is kept apart.

**Why Runner builds its own container.** The one that comes with the harness installs whatever is
newest. At least 40 of the 291 steps, in 21 of the 65 problems, could not pass in it on 19 December 2026, however good
the model's code was. Those 21 problems ask for something that is missing there. We ran them in it, and 40 of their
118 steps failed with import errors. The other 44 problems were not run in it. Newer SciPy has no `simps`
(problems 2 and 28), matplotlib is missing (problem 80), and 31 tests import the authors' `scicode` module, which is
not installed. So a SciCode score from this harness with its own
container is too low. Runner uses Inspect's public `--sandbox` option to swap the container. Prompts,
tests and grading stay as they are. Ours has a fixed base image, hash-locked packages with SciPy 1.13.1, and the
authors' own comparison module. `prepare` checks every installed file against a pinned digest.
The authors publish solutions for 15 other problems. In our container 48 of those 50 steps pass, on x86 and on
ARM. The other two fail because of their stored answers: one depends on the last digits of a very large angle,
the other on a clock that shows zero for a short calculation.

**Model-written code runs only in there:** no network, no folder of yours, no Docker
socket, no root, no credentials. It gets 2 processors, 8 GB of memory (3 GB of it for files), 512 processes,
and 5 minutes per step, the harness's default. Runner refuses to start if Docker itself has less than that. Steps are tested one after another. Each
problem starts in a new container. Docker itself is the wall, so keep it up to date. If you connected an
experimental worker to a Hub, the Hub can queue this panel, but only after you prepared it here.

**What differs from the other panels**

- A problem counts once. Inside it is one entry per step: reply length, time, how the reply ended, and whether it
  passed. An interrupted problem is asked again from its first step, and finished ones are kept.
- A problem has two times. `seconds` is model response time, added up over its replies. `problem_seconds` is how long
  the whole problem took: replies, tests and harness work, but not starting the container and copying the data.
  Tokens are added up like `seconds`. If one reply's time or count is missing, the problem's total is unknown, never
  smaller. Its grade stays.
- `rescore` runs the saved replies through the whole benchmark again. It asks no model, but the tests need
  the container, so `rescore.json` says `test_container_used`. No separate authors' scorer is pinned.
- The total-token limit is checked after each problem, not after each reply.
- `tests_out_of_time` counts steps stopped by the clock. Those depend on this machine's speed.
- Three of the 291 steps have no test, because the authors supply their code in their own runs. The harness asks
  for them and passes any code that runs. `steps_without_a_test` and `passed_without_a_test` show them. None is
  among the 6.
- **One reply that ends the program early can solve a whole problem.** The harness puts its tests after the model's
  code and looks only at how the program ended. Code such as `exit()`, `sys.exit(main())` or `unittest.main()` passes
  its own step untested, and every later step too, because their tests run the earlier code again. We do not change
  those grades. Our container notes when the harness's test module is loaded, just before the first test.
  `infergrade_check` beside each score counts the passed steps and solved problems without that note, or whose code
  holds a call that ends the program. It also gives both figures as if those steps had failed. This is our hint, not the
  benchmark's. It can flag harmless code, and a step that is not counted is no proof that all its tests ran.
- **The stored answers are within reach of the model's code.** They are in the same program, so
  `def f(x): return target` passes. That is upstream's design, and nothing in the report flags it.
  Read the saved replies before you trust a surprising score.
- Give the server room for the whole conversation: up to 10,000 tokens of questions (4,000 for the 6 problems)
  plus all replies. With 4,096 output tokens per reply, that is 32,768 for the 6. A conversation that does not fit
  gets no score.
- The harness needs 6 GB of memory for itself while it copies the test data into a container, besides the container's
  8 GB. Each problem takes about 10 seconds for that copy, and a few seconds for each step's test. The container takes
  0.6 GB of disk.
- If Runner itself is killed, a container can stay behind, idle. The next start for that run, or its next `rescore`, removes it, or use
  `docker rm -f $(docker ps -aq --filter label=infergrade.scicode)`.

## Files

`report.json` holds counts, settings, token totals, lengths, times and per-item outcomes without
question or reply text. Where there is something to say beside a score that stands, `caveats` lists it: each entry
has a name (`caveat`), the count (`items`, `of`) and a sentence (`words`). A run that asked everything and has no
score has `no_score`, with a `reason` and a sentence. `private/` (owner-only) holds the native logs, questions,
replies and server log. `run.json` records identity and attempts, and is what
`--resume` checks. EvalScope saves replies at once but publishes grades only when
it finishes, so an interrupted run shows its replies as `ungraded`.

## Limits of this version

- The report says what the template and replies showed about thinking.
  `none_observed` is not proof that thinking was off, and a model without a thinking
  switch makes all three protocols behave alike in this respect.
- `prompt_without_switch` is about one prompt: a single short question with no system
  message and no tools, as this server rendered it. A template can treat a long
  conversation or tools differently. llama-server fills in a default of its own before the
  template runs, as described above, so the value belongs to this server build and this
  template together, and another engine can start the same model file in another state. It
  shows the prompt, not the replies: a model can think after a prompt that looks like "off",
  and can leave it out after one that looks like "on". Thinking that the server neither
  separates nor leaves inside `<think>` tags is not counted at all.
- The probe is not part of what a resume compares. A resume is refused if the build, model or
  chat template changed, which fixes the value on a managed server. On an attached server
  that was restarted with other options it could change between attempts, and the report
  then shows only the last one.
- `default_v1` has only run against a stand-in server so far, not against a real model or
  the real harnesses. `index-components` and the experimental worker refuse it by name.
  Agent tasks share this lane's request check, so they accept it; that path is untested.
- Inspect panels are regraded by Inspect only. No separate authors' scorer is pinned
  for MMLU-Pro, BBEH or GPQA Diamond, and the report says so. BBEH's scorer in inspect-evals is a
  copy of its authors' code.
- EvalScope makes up to five attempts per question and its client library retries
  inside each, so one question can send up to 15 requests. Managed runs record how
  many generations the server logged, so discarded ones show up as a surplus.
  Inspect makes up to three attempts with the same inner retries, so up to 9 requests.
- On an attached server Runner cannot confirm which sampler was used. vLLM can also
  take defaults from the model's `generation_config.json`.
- llama-server does not log the seed, so a run cannot prove that it took effect. A
  comparison is withheld if two seeds gave exactly the same replies.
- For managed vLLM, the readers of its log follow the wording in the source of the pinned release, not a recorded log.
  If the real one differs, a run is refused or gets no score.
- The log check reads llama-server's format at b13368. A build that logs differently
  gets no score until its format is added.
- The server is identified by the digest of its binary and of the shared libraries
  beside it. Libraries stored elsewhere, as Homebrew does, are not covered. It is
  not matched to a managed Runner build.
- Split GGUF files are refused.
- A reply that is nothing but a data URI or an `attachment://` link stops an Inspect run
  with an error, because Inspect stores such text differently in its log.
- If only the small supervisor process beside the server is killed, the server
  keeps running and has to be stopped by hand.
- No GPU placement evidence beyond the server's own report.

## Offline plans

Preview the first private full IFBench cell with
`infergrade public-benchmark plan --panel ifbench-all-pilot-v1`. This reads
Runner's pins and prints requested settings for Spark Q4_K_M, seed 1, with
thinking requested. The plan covers all 300 rows in pinned file order,
including the 30 previously screened rows. It cannot establish independent
confirmation or contribute to a ranking.

Add `--check-data` to verify the already prepared IFBench file and compute the
panel digest. Add `--setups FILE` to verify the local experimental setup named
`spark-x2.6-4b-q4`, including its model and server files. The server digest is
checked against that local file's declaration by default.

Add `--packet-a /path/to/packet-a.tar.gz` alongside
`--setups FILE` to check the original two-GPU CUDA receipt. Runner verifies the
archive against the producer commit `36c9adb809bf2ddc47c5ce84fdbf1563986ebe27`
in an isolated Python process using the packaged verifier and matches the executable and adjacent library
hashes to that receipt. It reads the original archive without unpacking it to
disk. The receipt is unsigned. The check establishes file consistency only,
and excludes system libraries outside the server directory.

Planning downloads nothing, launches no model and returns no grades. The nested
job describes the requested work. Both the worker's paired-only queue and the
executable panel registry still exclude this reference run. Execution requires
separate wire, attempt accounting and dual offline regrade checks.

For native staging, `public_benchmark_plans.build_request(panel_id, setups)`
returns a private validated request, including paths. Keep it local.
`materialize_panel(panel_id, cache)` returns the resolved harness home, panel
and source rows for the normal EvalScope adapter. Both regrade readers check
the raw-file pin again. `bind_packet_a(panel_id, setups, archive)` returns
the private request and a path-free receipt for the matching b13368 runtime.
A plan asks for one slot. GPU assignment, actual slot count, context and
effective server settings remain unverified. Generic execution refuses this
panel even with a matching receipt.

### Local Spark cell under review

The private ifbench_cell.advance API rechecks the setup, Packet A, prepared harness and files.
Admission is closed. The managed adapter is a port of 5dde1ca1 for just Spark on GPU 0.
Only inert adapters exercise the cell in tests. Keep the output directory private and intact.
A reservation, checkpoint or grade error blocks reuse. Never start another directory to
bypass it. Accounting covers only this directory, with wall seconds rounded up for each
generation attempt, excluding independent offline regrades. Receipts are unsigned.

The version 1 pilot_only projection binds to the canonical Runner plan digest. Only a
complete 300-answer panel with matching native, fresh EvalScope and author grades has
strict_passed. Incomplete attempts report counts and seconds. Unresolved regrades
return refused without a score. Ambiguous wire histories fail closed. interrupted_cost returns closed receipt charges
only for an outstanding draw, without inferring an answer count. Inline tags and separate reasoning are independent counts. No ranking or admission.

For this local Linux adapter, use a private directory owned by the effective user
with mode 0700. Runner checks POSIX ownership and mode before opening the lock.
The checkpoint reserves grading before the first sidecar write and stores the
final verdict digest. A missing, partial or altered verdict cannot trigger another
pass. Older completed checkpoints without this reservation cannot be resumed.
This does not detect replacement of the entire unsigned history.

Offline compatibility checks use the checked-in b13368 LFM3 one-reply trace
as a negative control. The positive multiline Spark case changes its settings
and chain synthetically. It does not establish how the Spark build logs disabled
stages. The author output fields follow the pinned evaluation_lib.py OutputExample.
Physical Spark logs and parity with both pinned scorers still require independent
validation before opening admission. A retry requires more than 60 seconds
remaining and an unused attempt. An interruption preserves the previous charges.
