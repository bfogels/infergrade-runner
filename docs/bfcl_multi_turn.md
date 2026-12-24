# BFCL multi-turn (experimental, diagnostic only)

Whole conversations in which a model has to use tools. The panel `bfcl-multi-turn-40-v1`
runs in the [public benchmark lane](public_harness_lane.md) with Inspect 0.3.298 and
inspect-evals 0.30.0, unchanged. The harness asks, runs the benchmark's simulated tools
and grades. Single requests, where no tool is run, are a benchmark of their own that is
counted: [BFCL single-turn](bfcl_single_turn.md).

**It has weight 0.** The harness authors say their checker may fail good conversations,
and we found cases ourselves (below). Every report, regrade and comparison carries
`"diagnostic": {"headline_weight": 0}`, in the file and on screen. `index-components` shows it
beside the components of a capability index but never judges it, and refuses rules that try.
Code that combines results of several benchmarks has to pass its reports through
`public_harness.headline_reports`, which refuses this one by default.
Comparing two setups of one model stays possible, because both meet the same checker.

## Use it

```bash
infergrade public-benchmark prepare --harness inspect
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one
```

Use `"panel": "bfcl-multi-turn-40-v1"` and at least `"context_tokens": 32768`. Runner
refuses less.

**Plan for the cost.** Runner switches the prompt cache off, so every reply reads the
whole conversation again, tools included. The benchmark's own reference answers need
409 replies and 2.0 million input tokens for the 40 conversations, with up to 17,300
in one request (counted with another tokenizer than your model's). A model that takes
detours needs more. The token limit of a run is checked after each conversation.

## What is in it

- **Data and tools:** `ShishirPatil/gorilla` at `dac44e7ac9db5ff26a01ab0c1ec5de5a1e703b7a`,
  Apache-2.0, 32 files, 2.7 MB. `prepare` fetches them once and checks each digest. Every
  run works on a fresh copy, offline. A test compares the copy with what the harness
  downloads itself.
- **Panel:** 10 conversations from each of 4 categories: `base`, `long_context`, `miss_func`
  (a tool is missing at first) and `miss_param` (a detail is missing at first). The rule is
  written in the panel file and was fixed before any model ran. No two
  conversations share a scenario.
- **Left out by that rule:** 13 of the 800 conversations in which the harness marks the benchmark's own
  answer wrong, and 43 that it cannot grade when they are cut short. One is in both lists.
- **So the panel has no look-up-only conversations.** The 43 are all those whose reference answer leaves the simulated
  world as it was: 24 only look things up, and in 19 nothing remains of the change, for example
  when a flight is booked and then cancelled. They are also shorter: 3.4 reference calls on average, against 5.9 in the panel.
  A model that is good at looking things up gets no credit for it here.
- **Off:** web search and memory. Their tools cannot be loaded, because what they import is
  not installed. The retired `composite` category is not used.

## What the model is sent

Read from the raw requests of test runs with a stand-in server.

- The user's messages, the tools in the request's `tools` field, earlier tool calls
  and their results. No system message. A `miss_func` conversation also gets the
  benchmark's own line when a tool is added.
- **Thinking goes back.** The harness returns the thinking of every earlier reply in the
  `reasoning_content` field of that reply. The model's chat template decides
  whether to keep it.
- **Thinking inside the reply is sent back changed.** If a server leaves `<think>` text in the reply,
  the harness returns it as `<think internal="InRoaW5rIg==">`, which no model was trained on. A server
  that Runner starts separates thinking. Start your own with its reasoning parser on, and check that
  `inline_think_tag` is false in the report.
- A reply that came with thinking is sent back with a line break in front of its text.
- The harness shows a model at most 16 KB of one tool result. The checker uses all of it.
- A call to an unknown tool, or with arguments of the wrong type, is refused by the
  harness. The model sees the error and can try again.

**Tool arguments are never run as code.** They are read as JSON, or as plain YAML values, and
handed to the simulated tools, which keep their files, orders and messages in memory. A test reads the
source for anything that could run text, and another sends hostile arguments. The authors' own
evaluation package does call Python's `eval` on model output. Runner does not use it.

**One tool can be kept busy.** `logarithm` accepts any precision, and a huge one keeps the harness
calculating. The turn limit does not help then, as no reply is asked for. Such a run ends only
at its `wall_seconds` limit or when you stop it, and can meet the same call again after a resume.

## What is recorded

A conversation is one item. It is never split, and an interrupted one starts again from its
first turn. Length, time and ending cover all its turns and calls:

| Field | Meaning |
|---|---|
| `finish_reason` | `stop`: every user turn was answered. `turn_limit`: stopped after 50 replies. Anything else gives no score |
| `seconds` | **Time per task:** elapsed time of the whole conversation, tool calls included |
| `response_seconds` | Time the model spent on its replies, summed. The summary calls the total `generation_seconds` |
| `input_tokens`, `output_tokens`, `reply_tokens` | Sums over all replies, and the length of each |
| `user_turns`, `replies`, `tool_calls`, `refused_tool_calls` | Counts |
| `hit_token_cap` | Some reply was cut off, or the conversation was stopped. A reply is cut off when the server stopped it at the limit, not when it ended by itself at exactly that length |
| `empty_answer` | Some reply had neither words nor a call |
| `grading_note` | Why the checker failed it: `state` or `response` |

- **No partial sums.** If one reply has no valid time, both times of that conversation are null, and
  so are the run's totals. The same holds for token counts. A conversation without a known time
  has met no deadline. Its grade stays, except that a reply without a length is never graded.
- **Nothing is said per reply.** Time and tokens are totals of a conversation, so a curve such as
  "correct and finished within N tokens" makes no sense here. Reports and comparisons leave it out, and `check-curve`
  refuses this panel. `output_tokens_per_item` in a request limits each reply, not a conversation.
- **50 replies are the limit.** The reference answers need at most 14 in this panel. A stopped
  conversation is graded by the harness, always as failed. The authors also stop a model,
  after 20 steps in one user turn, and count it as failed.
- **A reply that keeps failing stops the run without a score.** llama-server answers with an error when it cannot
  parse a finished reply, such as a broken tool call. The harness asks for that reply again, up to 9 times in all. If
  none works, the reason is `the_server_kept_failing_on_one_reply`. Conversations graded before that are kept, and
  `--resume` goes on from there. With greedy replies the same error can return each time.
  If a later try works, the conversation counts. `failed_attempts` shows how often that happened. With
  sampled replies it means that a model got more than one chance to write a readable call.
- **A conversation that outgrows the context stops the run without a score.** The reason is
  `a_conversation_did_not_fit_the_context`. Start again with more context.
- `rescore` runs the whole task again with the saved replies. The endpoint repeats
  a reply only to exactly the same request. No second, independent checker is pinned.

Do not compare these scores with the public leaderboard. Inspect's checker looks at the
state of the simulated world once, at the end. The authors' checker looks after every turn,
and also fails a turn without any call where one was expected.

## What we know about the checker without any model

We played the benchmark's own reference answers for all 800 conversations through the
harness. It marked 13 wrong, so no model can pass them by doing the expected thing:

- **Scenarios 90 and 147, in all 4 categories.** The harness keeps a call's arguments, and the simulated
  tool later changes the same list. When the checker replays the call, the change is made twice.
- **Scenario 173, in all 4 categories.** The only ticket has the number `ticket_001`, but the tool accepts whole numbers only.
- **`miss_func_49`.** The answer uses a tool that has not been offered yet.

These are left out of the panel. They say nothing about good answers that differ from the
reference, which is the larger risk and needs people.

## The audit

**Question:** of the conversations the checker fails, how many did the model really get wrong?

```bash
python3 -m infergrade.bfcl_audit draw --run runs/a --run runs/b --output audit
python3 -m infergrade.bfcl_audit next --audit audit --reviewer r1
python3 -m infergrade.bfcl_audit record --audit audit --reviewer r1 --case 001 --verdict model_error --reason "..."
python3 -m infergrade.bfcl_audit report --audit audit
```

1. **Choose the runs first,** before looking at their scores, and write them down. Take several model
   families, because the share of checker errors depends on how a model works. Runs must be finished and regraded.
2. **Draw once.** At least 50 failed conversations, 60 by default, with the same share of every
   category's failures. The order comes from a fixed seed and the runs' digests, so it cannot be drawn
   again until it looks better. Choose the size before drawing.
3. **Judge alone.** Each case has one sheet: what was asked, what the model called and got back, what the
   checker expected, and its reason. Sheets do not name the model, its quantization or the run. Texts longer than
   4,000 characters are cut there, and the sheet says so. Do not open the subfolder `do-not-open`, which holds the key and
   everybody's verdicts, or the run folders until all reviews are in. Sheets hold private
   text and stay on this machine.
4. **Decide by the user's request and the tools on offer,** not by the expected calls alone:
   - `model_error`: the model did not do what was asked, changed something nobody asked for, gave up or was stopped.
   - `checker_error`: a careful user would accept what the model did. For example, it reached the same result
     with other calls or left out a look-up that nobody needed, or the expected answer is itself wrong or out of reach.
   - `unclear`: both readings are fair, or the sheet does not show enough.

   Give a reason that names the turn. A review is final.
5. **Two reviews for a third of the cases,** at least 20, chosen by the same seed. The two
   must be independent. Reviewers can be people or AI agents, but two copies of one agent are not
   independent. The report gives plain agreement and Cohen's kappa. If two reviewers differ, the
   case counts as unclear, and nobody breaks the tie.

`report` shows nothing but progress until every review is in. The tool never judges and never changes a score.

**What the tool cannot check.** Two labels can be the same person. A reviewer can open the closed folder. Someone who edits
a saved verdict by hand into another valid one is not noticed. Sheets, though, are checked against their digests. So write
down who reviewed, and treat the result as no better than the care taken.

### The decision rule

Written on 19 December 2026, before any model ran on this panel.

| Decision | Condition |
|---|---|
| `may_be_considered_for_headline_weight` | The whole 95% interval is at or below 10%, and reviewers agree on at least 80% of the double cases |
| `stays_diagnostic` | The whole interval is above 10%, with the same agreement |
| `unresolved` | Anything else. The weight stays 0 |

- **Why 10%.** Take two models that fail 30% and 60% of the conversations. If a tenth of all failures are
  the checker's, it moves the gap between them by 3 points. That is the margin our comparisons use as an example of
  a loss that matters. Above it, the checker could decide a ranking.
- **Why the interval and not the share.** A small sample with no checker errors proves little.
- **Why unclear cases count.** The upper end counts them as checker errors, the lower end does not. So
  doubt never clears the benchmark.
- **Why repeats count as copies.** One conversation can fail in many runs for one reason.
  The interval uses the effective number of cases, n² divided by the sum of squared repeats.
- **Why 80%.** If reviewers cannot agree on what an error is, the share means nothing. Kappa is shown but not used,
  because it breaks down when nearly all cases fall in one class.

**This panel can rule BFCL out, but it can hardly clear it.** Without a single checker error the interval reaches 10%
only with 35 different conversations of equal weight. Clearing needs a larger panel, fixed before it runs.

Passing the rule does not give BFCL any weight. That is a separate decision by the maintainers, and two things stay
open: conversations that the checker wrongly *passed* are not audited, and the result holds for the audited panel and harness
version only.
