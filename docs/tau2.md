# tau2-bench retail (experimental)

Whole customer service conversations in a simulated online shop. The model under test is the
**agent**: it has the shop's policy, 15 tools, and a customer who wants an order cancelled,
changed, returned or exchanged. A second model plays the **customer**. Three panels,
`tau2-retail-12-v1`, `-36-v1` and `-114-v1`, run in the
[public benchmark lane](public_harness_lane.md) with Inspect 0.3.298 and inspect-evals 0.30.0,
unchanged: its task `inspect_evals/tau2_retail`. The harness writes the instructions of both
sides, runs the shop and grades. Runner writes no prompt, parses no reply and grades nothing.

**Read this before you trust a score:**

- **A score depends on the customer model.** Compare scores only between runs with the same
  customer file and settings, which a run's identity records. Do not compare them with
  published tau2 numbers: those use a strong API model as the customer, grade several tries of
  each task, and run the benchmark authors' own code, not this harness.
- **The grader makes mistakes.** An independent audit (arXiv 2607.02577) of the benchmark
  authors' own evaluator, with one agent model, found it disagreeing with experts on 11 of 112
  retail tasks: 8 were wrongly failed and 3 wrongly passed. The grader here is this harness's
  version of that evaluator. We have not repeated the audit.
- **Seven of the 114 tasks pass when nothing is done at all.** See
  [what can turn a wrong conversation into a pass](#what-can-turn-a-wrong-conversation-into-a-pass-or-a-right-one-into-a-fail).

## Use it

```bash
infergrade public-benchmark prepare --harness inspect
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one
```

The request names two models. `customer` is needed for these panels and refused for all others:

```json
{
  "request_version": "infergrade.public_harness_request.experimental_v1",
  "panel": "tau2-retail-12-v1",
  "protocol": "reference_v1",
  "sampler": {"settings": {"temperature": 0.6}, "source": "https://huggingface.co/…/blob/<commit>/README.md"},
  "model": {"label": "agent-q4", "path": "/models/agent.gguf", "sha256": "…"},
  "customer": {"label": "customer-4b-q4", "path": "/models/customer.gguf", "sha256": "…", "context_tokens": 16384, "threads": 6},
  "server": {"mode": "managed", "binary": "/opt/llama-server", "binary_sha256": "…", "context_tokens": 32768, "gpu_layers": 99},
  "limits": {"output_tokens_per_item": 8192, "total_output_tokens": 2000000, "wall_seconds": 14400, "request_timeout_seconds": 1800}
}
```

- **The agent's server needs a context of at least 32,768 tokens.** Runner refuses a server that
  reports less. The tasks' own solutions already send requests of up to 9,733 tokens, a real
  conversation has more turns, and a reply needs room on top.
- Only a managed llama-server: the customer runs on the same binary. Conversations run one at a
  time. Managed vLLM is refused.
- `output_tokens_per_item` limits each reply of the agent, not a conversation.

## The two models

| | The agent | The customer |
|---|---|---|
| Who | The model under test | Whatever `customer` names |
| Server | The run's managed llama-server, as for every panel | A second llama-server from the same binary, started for the run and stopped with it |
| Where | As the request says (`gpu_layers`) | Processors only (`-ngl 0`), with `customer.threads` threads |
| Thinking | As the protocol says | Off (`--reasoning off`) |
| Prompt cache | Off, as for every panel: each reply reads the conversation anew | On: its one slot keeps what it has read |
| Sampler | The request's | Greedy. Every other sampler is named on its command line and off |
| Reply limit | `limits.output_tokens_per_item` | 1,024 tokens (`--predict`) |
| Log | `private/server.log` | `private/customer.log` |

**Why the customer is on the processors.** A run should be able to use all of a machine's GPU
memory for the model under test. A customer on the GPU would take some of it, and a model that
only just fits could not be measured at all. The customer writes a few sentences per turn, and
with the prompt cache it reads only what is new, so processors are enough.

**What the harness sends each of them.** Read from the raw requests of test runs with stand-in servers.

- *The agent* gets one system message, with the harness's instructions and the shop's policy
  (1,491 tokens), the 15 tools in the request's `tools` field (2,881 tokens) with `tool_choice`
  `auto`, the customer's messages as user messages, and its own earlier calls and their results.
  The first request of every conversation has 4,527 tokens. It keeps the run's sampler, thinking
  switch and reply limit. Token counts here are made with `o200k_base` over a request's messages and
  tools as JSON, which is another tokenizer than your model's.
- *The customer* gets the harness's guidelines and the task's scenario as a system message,
  one opening line, and then the agent's messages. The harness sends it a temperature of 0 and
  nothing else: no reply limit, no thinking switch, no sampler. So a model file's own sampling
  defaults would apply, such as a repetition penalty. Runner names every sampler on the
  customer's command line, where it takes precedence, and checks the customer's server log: it
  must show a greedy generation for every reply of the customer, with no penalty.
- **Earlier thinking of the agent is sent again only where its chat template keeps it.** Runner reads that
  from the server's `/props` (`chat_template_caps.supports_preserve_reasoning`) and passes Inspect's own option
  `--reasoning-history`, `all` or `none`. Where the server does not say, it is `none`. The setting is part of a run's
  identity (`harness.generate`), and the report has `reasoning_history` with `sent` and `because`. The reason:
  [a template that keeps it and does not get it](capability_index_run.md#earlier-reasoning) led to garbled replies.
  The agent still gets every message, call and result. The customer never sees the agent's thinking.

**The reply limit of the customer is Runner's choice.** A customer that never ended a reply would
keep a processor busy until its context was full. 1,024 tokens are far more than a customer's
message needs. A reply that reaches the limit is passed on cut off, and `customer.replies_cut_off` counts it.

## What is in the panels

- **Data:** `sierra-research/tau2-bench` at `377cecff73b873e63430a0acfce00e0eff024855`, MIT, as
  shipped inside the pinned inspect-evals package, which Runner checks file by file. Nothing is
  fetched for it, and runs are offline.
- **All 114 tasks of the retail domain's `base` split,** ranked by the sha256 of
  `tau2-retail-v1:<id>`. `tau2-retail-12-v1` is the first 12 of that order and `tau2-retail-36-v1`
  the first 36, so each smaller panel is the start of the next. The rule is written in the
  panel file and was fixed before any model ran.
- **Nothing is left out.** The rule was to leave out any task that the harness cannot grade as
  passed when it is done perfectly. Played with its own solution, every one of the 114 passes.
- **Two kinds of task,** shown as `by_category`. In 103 the task's solution changes the shop's
  database (`database_changes`). In 11 it leaves it as it was (`database_stays`): the customer
  wants something the policy forbids, or only information. The panels hold 1, 5 and 11 of those.
- **Not used:** the other domains. Airline is graded with the help of a grading model, and
  banking is left aside. Telecom is graded by code too, but its customer has tools of its own:
  see [telecom](#telecom-is-not-built-yet-first-the-customer-has-to-be-measured).

## How it is graded

By the harness's `retail_scorer`, at the end of the conversation. A conversation passes when both hold:

1. **The shop's database is what the task's own solution leaves behind.** The harness plays the
   task's reference calls on a fresh copy of the shop and compares the two databases.
2. **The agent said what it had to.** For 38 tasks the benchmark lists texts, mostly amounts.
   Each must appear somewhere in the agent's messages to the customer. Case is ignored, and so
   are commas in what the agent wrote.

Nothing else is looked at: not which calls the agent made, not their order, not whether it
asked the customer to confirm, and not what the customer said.

## How a conversation ends

| `finish_reason` | Meaning |
|---|---|
| `stop`, `transfer`, `out_of_scope` | The customer said `###STOP###`, `###TRANSFER###` or `###OUT-OF-SCOPE###`. These are the harness's own endings |
| `message_limit` | The customer was asked 100 times and never said a closing word. This is the harness's own limit |
| `turn_limit` | Both sides together had replied 200 times. This is Runner's limit, see below |
| `error` | The conversation itself ended in an error, or the run was stopped while it was under way. It is not counted, and a continued run asks it again |
| `unfinished` | None of the above. It counts as not passed, see [below](#a-score-is-held-back-only-when-the-number-would-be-wrong) |

All but the last two are graded by the harness as the conversation stands, also when that is a
pass: see [what can turn a wrong conversation into a pass](#what-can-turn-a-wrong-conversation-into-a-pass-or-a-right-one-into-a-fail).

**200 replies are Runner's limit.** The harness only stops after 100 rounds, and within a round it
lets the agent call tools without end. Runner passes Inspect's own `--turn-limit 200`, which counts
the replies of both sides. The tasks' solutions need at most 14 replies of the agent. No time
limit is set: it would make a score depend on the machine's speed. A run's `wall_seconds`
ends a run, not a conversation.

## Errors do not hide

The harness catches every error inside a conversation, prints a line, and goes on with its
next round. So a request that a server refused becomes a turn that never happened, the
conversation is graded all the same, and the harness's own log reports success. Runner reads
every request of every conversation from Inspect's log and draws the line **at the request**.

"For good" means that the same request was not answered afterwards. Inspect sends a request
that failed again, as for BFCL, except one that the server refused as too long. And the harness
asks the customer the same again in its next round.

### A score is held back only when the number would be wrong

Whatever else happens is shown, counted, and carries its caveat. So what keeps the harness's
grade of a conversation from being its result falls into three kinds.

**1. The conversation outgrew a context: it counts as not passed, and the run keeps its score.**
The model did not complete the task within the context it was given. That is the same
convention as for a reply that is cut off at its token limit. It holds for the customer's
context too: the request declares both sizes.

| Name | What happened |
|---|---|
| `a_conversation_did_not_fit_the_context` | The agent's server refused a request as too long, or a reply of the agent ended because the context was full. More context may change the result |
| `a_conversation_did_not_fit_the_customers_context` | The same for the customer. Raise `customer.context_tokens` |

There is no limit on how many conversations may end like this. The report says how many did,
for which side, and what the score would be if all of them had passed, see
[what is recorded](#what-is-recorded). No score of this run could be higher than that.

**A reply that the context cut short counts as one that did not fit.** llama-server refuses a
request that is longer than its context. One that fits with too little room it answers, and
the reply ends where the context does, with the same finish reason as a reply that reached its
limit. On b13368 a request of 625 tokens in a context of 768, with 512 tokens asked for, came
back with 143 tokens and `length`. The harness passes such a reply on as it is. Runner tells it
from the model's own cut-off: for either side, a reply that was cut off below that side's limit,
or a request that fills the context together with its reply. Such replies are counted as
`replies_cut_by_the_context`, not as `replies_cut_off`.

**2. A server kept failing on one reply: no grade, no score, and the run can be continued.**
This is not the model's failure, so the conversation is not counted against it.

| Name | What happened |
|---|---|
| `the_server_kept_failing_on_one_reply` | An error for a request to the agent, each time it was tried, that is not a refusal as too long: no connection, a time-out, any other error of the server |
| `the_customers_server_kept_failing_on_one_reply` | The same for the customer |
| `customer_server_exited` | The customer's server went away |

The run ends after that conversation, under the name. The conversation carries the name as
`no_outcome`, and the summary counts such conversations as `without_an_outcome`. **Continue
the run with `--resume`:** before the harness is started again, Runner has Inspect mark that
conversation as invalid in its log, with Inspect's own `invalidate_samples`, and Inspect's
`eval-retry` then runs it again from its first message. Every other finished conversation is
kept. If the server fails on it again, the run ends the same way again. Inspect reads and
writes its whole log for that mark, which takes time and memory for a long run: more than four
minutes and 4.8 GB for a log of 114 short conversations, see
[what was verified](#what-was-verified-and-what-was-not).

**3. Nothing that can be trusted came out of the conversation: it counts as not passed, and the
run keeps its score while such conversations are few.** The harness holds each of these as
finished and would not ask it again.

| Name | What happened |
|---|---|
| `the_customer_ended_a_conversation_before_the_agent_replied` | A customer model that says its closing word at once. Nothing of the agent was measured, and the harness would pass such a conversation whenever the task needs no change |
| `a_conversation_ended_without_a_closing_word_or_a_known_limit` | It ended in no way listed above, or by a limit that Runner did not set |
| `a_reply_of_the_agent_has_no_known_ending_or_length` | A reply with another finish reason than a normal end, a cut-off or a call, or without a token count, or longer than its limit |
| `a_reply_of_the_customer_has_no_known_ending_or_length` | The same for the customer, and a reply of the customer that is a tool call |
| `the_harness_gave_a_conversation_no_single_grade` | Not exactly one grade of passed or failed |

**The limit.** The run keeps its score with one such conversation in twenty, with one on a
panel of fewer than twenty, and, at the end, with no more of them than half the width of the
score's 95% interval, counted in conversations. Up to there, the bound they put on the score is
small beside what the score leaves open anyway. In numbers: one of 12 conversations, one of
36, and five of 114, or fewer of 114 when the score is close to 0 or 1. With more, the run has
no score and ends as `too_many_conversations_ended_without_an_outcome`, as soon as the first
part of the limit is passed: the rest could not change that. This is the rule that the lane is
getting for items without a grade on every panel (`edf33830` on `develop-claude-caveats`),
kept here in `too_many()` until the two are merged.

A conversation of kind 1 or 3 carries its name as `counted_as_failed`, its `scores.correct` is
0, and `harness_grade` holds what the harness itself gave it. If a conversation is of more than
one kind, a server's failure decides: it has no grade and is asked again.

**These stay gates, and take the score away whatever else is true:** the floor in the report
differing from the panel's, replies that the server logs do not account for, settings other
than the declared ones, and a regrade that disagrees.

**A reply that the server could not read is the model's failure, not the server's.** When
llama-server cannot read a finished reply of the agent, such as a broken tool call, it answers
the request with an error. With the same seed the model writes the same reply at every try, so
the request fails for good. If that ended the run, a model that wrote one such reply anywhere
in a panel would never get a score. So here the harness's own way stands: the turn is dropped,
the conversation goes on and is graded, and the reply is counted as
`replies_the_server_could_not_read`.

- Runner recognises it by the status 500 and the first words of the server's message, `Failed
  to parse input at pos` and a number, and by nothing wider. Any other error stays a server's
  failure. For the customer, who has no tools, this error stays its server's failure too.
- **On b13368 with the one small model we had, this error never came.** Twenty-seven broken
  calls of some twenty kinds, cut off by the limit, ended by a stop string, with a closing tag
  made impossible, in another syntax, all came back with status 200: a call whose arguments
  are not JSON, or the tag as plain text. Inspect refuses such a call and tells the model, like
  any call the shop refuses. `tool_calls_not_json` counts those. So whether the retries of this
  error repeat the same text on a real server was not seen. The rule stays either way.

**What else the harness swallows stays the model's.** A call that the shop refuses, or whose
arguments Inspect cannot read, goes back to the model as a message, and its turn goes on. Only
an error that is none of these ends the agent's turn: Runner's limit of 200 replies, a reply
that the server could not read, or an error inside a tool that the harness did not expect. The
harness then throws the replies of that turn away, and what their calls changed in the shop
stays changed. Such replies are counted as `replies_dropped`, and the conversation keeps the
harness's grade.

**`failed_attempts` counts every try that got no reply:** the ones that Inspect's client
repeated by itself and that were then answered, and the last try of a request that never was.
With sampled replies a try that was answered later means that a model got more than one chance.

The conversation in which any of this happens still runs to its end first. Runner sees a
conversation only when the harness has saved it.

## What is recorded

A conversation is one item. It is never split, and an interrupted one starts again from its
first message.

| Field | Meaning |
|---|---|
| `scores.correct` | 1 or 0: the harness's grade, or 0 for a conversation that counts as not passed for another reason |
| `counted_as_failed` | That other reason, by one of the names of kind 1 or 3 above. Null where the harness's grade is the result |
| `harness_grade` | What the harness itself gave the conversation, 1 or 0, also where it does not count. Null where it gave no single grade |
| `grading_note` | Why the harness failed it: `database` or `information` |
| `finish_reason` | How it ended, as above |
| `seconds` | **Time per task:** elapsed time of the whole conversation, with the customer's replies and the tools |
| `response_seconds` | Time the agent spent on its replies, summed. The summary calls the total `generation_seconds` |
| `input_tokens`, `output_tokens`, `reply_tokens`, `largest_request_tokens` | The agent's alone: sums over its replies, the length of each, and its longest request |
| `rounds`, `replies`, `tool_calls` | How often the customer spoke, how often the agent replied, and its calls |
| `refused_tool_calls`, `tool_calls_not_json` | Calls that were refused with a message to the model, and those among them whose arguments are not JSON |
| `replies_cut_off`, `hit_token_cap` | Replies of the agent that the server cut off at the limit. `hit_token_cap` is also true for a conversation that a limit stopped or the context cut |
| `replies_cut_by_the_context` | Replies of the agent that ended because the context was full |
| `replies_dropped` | Replies of the agent that the harness threw away with their turn |
| `replies_the_server_could_not_read` | Requests to the agent that the server answered with its parse error each time. They are in no other count of replies, as the server gave none |
| `empty_answer` | Some reply of the agent had neither words nor a call |
| `failed_attempts`, `gave_up`, `did_not_fit` | Tries of requests to the agent that got no reply, whether a request failed for good, and whether the conversation did not fit the context |
| `no_outcome` | The server's failure that leaves the conversation without a grade, by name. Null for every other conversation, also for one that was marked to be asked again |
| `customer` | The same for the customer, kept apart: its replies, their lengths, its tokens and time, replies cut off at 1,024 tokens or by its context, and failed tries. **The customer's tokens are not the model's** and are in no total of the run |

- **No partial sums.** If one reply has no valid time or length, the total of that conversation is null,
  and so is the run's. A reply of the agent without a length is never graded.
- **Nothing is said per reply,** as for BFCL multi-turn: no curve "correct and finished within N
  tokens", and `check-curve` refuses these panels.
- The summary's `conversations` section has the totals, how the conversations `ended`,
  `failed_because_of`, `without_an_outcome`, `by_category`, the customer's totals,
  `passed_without_a_tool_call` and `passed_on_a_limit`.
- **`conversations.counted_as_not_passed` is the caveat beside the score:**

  | Field | Meaning |
  |---|---|
  | `outgrew_the_context.agent`, `.customer` | Conversations that outgrew the model's context, and the customer model's |
  | `came_to_nothing` | Conversations of kind 3, by name |
  | `conversations` | All of them together |
  | `passed_by_the_harness` | How many of them the harness itself had passed |
  | `passed_if_they_had_passed`, `rate_if_they_had_passed` | The upper bound: the score if every one of them had passed. Null while the run has no score |
  | `in_words` | The same as a sentence, for a report |
- The report's `passes_when_nothing_is_done` is the panel's floor: how many of its tasks the
  harness passes when nothing is done at all.
- `attempts[].customer` says what the customer's server reported about itself and what its log
  shows. `identity.customer` holds the customer file's digest, its server's arguments and its port.

**The log.** Inspect saves the whole shop database several times with every conversation: 25 MB
as JSON, and it writes the file again after each. So these panels keep Inspect's own compressed
format (`.eval`), and Runner reads it with the harness's own Python, a conversation at a time
and without the database. The log of the 114 solutions is 52 MB.

**Temporary files.** The harness unpacks the shop's database into two temporary files for every
conversation and never deletes them, 5.6 MB each time. Runner gives it a temporary folder inside
the run's `private/` folder, and removes it when the harness has ended.

## Stop, continue and regrade

- `--resume` continues with the harness's own `eval-retry`. Finished conversations are kept.
  The one that was under way is saved by Inspect with an error, is not counted, and is asked
  again from its first message. So is a conversation in which a server kept failing on one
  reply: Runner has Inspect mark it as invalid first, see above.
- **A continued run needs the customer's port free.** Inspect keeps the customer's address in
  its log and reads it back, so the customer's server has to come back on the port of the first
  start. If another program holds it, Runner says so and starts nothing: free the port, or start
  again in a new folder. A resume with another customer, or other settings of it, is refused.
- `rescore` runs the whole task again without any model server. A local endpoint plays both
  sides: it repeats a saved reply only to exactly the same request of the same conversation, and
  the server's refusal of a request that was too long or of a reply that it could not read. The harness runs every tool call again
  on a fresh shop and grades again. `rescore.json` says whether the grades are the same
  (`harness_regrade_identical`) and lists the conversations that differ. A difference does not
  stop the command: it ends with exit code 4.
  Inspect's own `inspect score` would not do: it grades the database that the log saved, and
  not what the saved replies lead to.
- A regrade may take 15 minutes, a minute more for each conversation and 2 seconds for each
  reply. If it is not done by then, it is stopped and says so.
- `rescore` checks the agent's server log again, as for every panel. It does not read the
  customer's server log again. No second, independent grader is pinned.

## What can turn a wrong conversation into a pass, or a right one into a fail

Found by reading the harness and by playing scripted conversations through it.

- **Seven tasks pass when nothing is done:** their solution changes nothing and no text has to
  be said. A conversation in which the customer gives up, or the agent refuses everything,
  passes them. The panels hold 0, 3 and 7 of them, and each panel file gives its number as
  `passes_when_nothing_is_done`. In this benchmark every task begins with looking the customer
  up, so the summary counts `passed_without_a_tool_call`.
- **Only the end state counts.** An agent that breaks the policy on the way passes if the
  database comes out the same: one that changes an order without asking the customer first, or
  that never checks who the customer is.
- **A required text passes wherever it appears.** "It is not 10" holds "10". And a right answer
  in another form fails: "54.0" where the task lists "54.04", or an amount written in words.
- **The customer can spoil a conversation.** A customer that gives a wrong detail, forgets part
  of its scenario or stops early makes a right agent fail. This is the reason why scores
  compare only between runs with the same customer.
- **A conversation that a limit stopped can pass.** The harness grades it as it stands. On a
  task that needs no change, an agent that called tools until its 200th reply changed nothing
  and passes. The summary counts such passes as `passed_on_a_limit`.
- **A dropped turn leaves its changes behind.** See `replies_dropped` above. An agent that made
  the right change and then lost its turn passes, although the customer never heard of it.
- **A reply that the context cut short looks like one that reached its limit.** The harness
  passes it on and grades the conversation. Runner counts such a conversation as not passed, see
  [above](#a-score-is-held-back-only-when-the-number-would-be-wrong). It can only tell by the reply's length, so a reply that the
  context cut at exactly its limit counts as the model's own cut-off.
- **In 18 tasks the task's own solution holds a call that the shop refuses,** such as a look-up
  of a customer under a wrong e-mail address. The harness skips refused calls when it builds the
  expected database, so this costs nothing, but a refused call is not always the model's mistake.

## What was verified, and what was not

Without any model, with one stand-in server that makes scripted calls and one that plays the customer:

- **All 114 tasks pass with their own solution:** the task's reference calls one by one, then
  the texts it has to give, then the customer's closing word. This took 667 replies of the agent,
  at most 14 in one conversation, and 3.7 million input tokens, as each reply reads the
  conversation anew. The largest request has 9,733 tokens.
- **Seven tasks pass when the customer ends the conversation at once,** and 103 of the other 107
  fail on the database.
- Through the lane, on the 12-item panel: the solutions pass and the regrade agrees. Every request
  to either side is the one plain Inspect sends with the same options. Wrong, silent and idle
  agents get the harness's grade, and the regrade agrees. An agent that never stops calling is
  stopped after 200 replies and graded. A run that is stopped in the second round of a
  conversation goes on with the customer on its port, asks that conversation again and no
  finished one. A reply that the stand-in server refuses to read costs the agent its turn, the
  conversation is graded, and the regrade agrees.
- The three kinds of [conversations without the harness's grade](#a-score-is-held-back-only-when-the-number-would-be-wrong),
  through the lane and the real harness. Requests that either stand-in server refuses as too
  long, and replies that end below their limit: those conversations count as not passed, the run
  finishes with a score and the upper bound beside it, and the regrade gets the same refusals
  and agrees. A request that the model's server fails on nine times: the run ends without a
  score; continued, Inspect runs that conversation again and no finished one, the run completes,
  and the regrade agrees. A customer that ends one conversation of 12 at once: the run
  keeps its score, says 11 of 12 and that it would be 12 of 12, and the regrade agrees. With two
  such conversations of 12 the run ends without a score. A customer's server that goes away
  ends the run.
- Marking one conversation of a log of 114 as invalid, with Inspect's own functions, took
  4 minutes and 20 seconds and 4.8 GB of memory on the machine these checks ran on. The log was
  the one of the 114 solutions: 52 MB on disk and 1.2 GB as text. Real conversations are longer.
- On the real llama-server b13368, with a small model on processors: a request with only a
  temperature of 0 gets that model file's own repetition penalty of 1.1, and with the sampler
  named on the command line it gets none and the chain is `logits -> temp-ext -> greedy`. A reply
  stops at `--predict` with the finish reason `length`. A reply ends where the context does, with
  the same finish reason. A broken tool call comes back as a call whose arguments are not JSON.

With real models, both on processors: LFM3-1.7B as the agent with thinking on, Spark-X2.6-4B as
the customer, llama-server b13368.

- **One conversation ran from its first message to the customer's closing word** and was read,
  checked and graded: failed, on the database. The agent replied 10 times with 6 calls, wrote
  4,350 tokens and read 52,967, 6,703 in its longest request. The customer spoke 5 times with
  325 tokens. No reply was cut off and no request failed. The customer's cache worked: its
  second request read 160 new tokens.
- **The run was stopped and continued,** and the customer's server came back on its port.
- **That conversation regrades to the same grade from its saved replies,** with the lane's
  regrade steps and no model server.

**Not verified:**

- **No complete run with real models, and so no `rescore` of one.** The continued run was stopped
  by the test machine's memory pressure before its second conversation ended. One real
  conversation with one small agent says little about other chat templates, and nothing about
  how long a conversation takes on a GPU.
- Which customer model plays its part well. A customer of 1.7 billion parameters with thinking
  on did not: it spoke as if it were the agent, and it ended conversations before the agent had
  acted.
- The grader's error rate on real conversations. The audit named above is another group's.
- Whether a tool of the shop can raise an error that the harness does not turn into a message
  for the model. None was found, and all of them refuse a bad call with a message.
- llama-server's error for a reply that it cannot read, on a real server. The text Runner looks
  for is the one the lane's stand-in server sends, and b13368 did not produce it in our tries.

## Telecom is not built yet: first the customer has to be measured

`inspect_evals/tau2_telecom` is graded by code as well, and it is harder than retail. What we
found without a model, with scripted stand-ins for both sides:

- **The harness is sound on its own solutions.** All 114 tasks pass when the agent and the
  customer make the task's reference actions in their order: 322 replies of the agent, at most
  5 in a conversation, and 706 of the customer, at most 14.
- **No task passes when nothing is done.** In retail seven do.
- **The customer has 30 tools, the phone's, and makes 393 of the 516 reference actions.** The
  agent diagnoses and tells the customer what to do, and has 13 tools of its own. 288 of the
  customer's 393 steps take no argument, 56 take one and 49 two. Most are switches that flip a
  setting, so a step made twice undoes itself.
- The customer's first request has 3,750 tokens, 2,780 of them its tools. The agent's has 7,300.
- Only 15 different scenarios are told to the customer in the 114 tasks. The tasks differ in
  the state of the phone.

**So a telecom score depends on the customer much more than a retail score does.** Two things
can go wrong with a small customer model, and both would make the score measure the customer:

- It does not do what it is told: it calls the wrong one of 30 tools, or none, or the same
  switch twice, or ends the conversation early. Then a right agent fails.
- It does the agent's work: with the phone's tools in its hands it looks for the fault and
  fixes it unasked. The solutions of 23 tasks hold no action of the agent at all, so such a
  customer could pass them alone. Then a wrong agent passes.

A model of 1.7 billion parameters did the second at once. Given the customer's own first
request on llama-server b13368, with thinking off, it answered as if it were the agent, called
`check_status_bar` unasked and wrote the closing word in its first message. Told to switch
Airplane Mode off, it did call `toggle_airplane_mode` once, and then ran a speed test unasked.

**The check.** `scripts/tau2_customer_check.py` measures a customer model alone, through the
unmodified harness, with a scripted stand-in for the agent:

```bash
python3 scripts/tau2_customer_check.py --customer customer.gguf --server /path/to/llama-server --output check-perfect
python3 scripts/tau2_customer_check.py --customer customer.gguf --server /path/to/llama-server --output check-idle --agent idle
```

- `--agent perfect` (the default): the stand-in agent makes the task's own reference calls and
  tells the customer each of its reference steps, one step a message. A customer that does as it
  is told passes every task. What it passes is the ceiling this customer puts on any agent.
- `--agent idle`: the stand-in agent only says "One moment, please." A customer that waits to
  be told passes nothing. What it passes, it solved itself.
- `--wording named` tells each step with the name of the customer's tool instead of plain words.
  `--tasks` takes the first so many of one fixed order, 36 by default. `--gpu-layers` puts the
  customer on the GPU to save time. What it says does not depend on where it runs.
  `--turn-limit` ends a conversation after so many replies of both sides, 200 by default.
- The result is in `customer_check.json`: passes in all and by the task's persona, how many
  conversations held exactly the changes asked for, how they ended, and every conversation.

The agent's sentences in this check are the script's own. Its result is no benchmark score and
belongs in no index. It decides one thing: whether a customer model is fit for telecom. The
stand-in agent cannot answer a question, and the "Hard" persona is told to ask many, so read the
"None" and "Easy" tasks first.

**Measured.** On a rented RTX 4090 with Spark-X2.6-4B (Q4_K_M) as the customer, all 114 tasks:
with the perfect agent and plain wording 113 passed (Easy 38 of 38, Hard 36 of 36, None 39 of
40), with named wording all 114, and every conversation ended with a closing word. A check took
about ten minutes. So this customer does as it is told. The idle check was stopped after 51 minutes:
with an agent that only says "One moment, please." every conversation ran to the limit of 200
replies. What the customer changes unasked is therefore not measured yet. `--turn-limit 30`
makes that check short: an unasked change shows in the customer's first turns.

**What building it would take,** beside panel files: a reader for a customer whose replies can be
tool calls and whose requests carry tools, a regrade endpoint that tells conversations apart by
their order and not by the customer's first request, which 15 scenarios share, and a count of
the customer's own changes beside every score.

- A customer that keeps calling its tools is stopped by nothing in the harness. Without a limit,
  a stand-in customer made 2,700 calls in one conversation. Runner's limit of 200 replies of
  both sides covers the customer's calls too.
- The task ids hold characters that `--sample-id` reads as patterns, such as
  `[mobile_data_issue]airplane_mode_on|…`. Inspect matches an id literally first, and all 114
  are selected by their ids.

## tau3-bench: what it is, and why its retail domain does not replace this one

**What it is.** tau3-bench is release 1.0.0 of the same upstream repository,
`sierra-research/tau2-bench`, of 18 March 2026, under the MIT licence. The Python package is
still called `tau2`. It is on no package index: the `tau2` on PyPI is another project. Read
from the release notes, the changelog and the files of the tags `v1.0.0`, `v1.0.1` and
`v2.0.0`, and compared with the files in the pinned inspect-evals:

- **A fourth domain, `banking_knowledge`:** 97 tasks and a knowledge base of 698 documents
  that the agent has to search, with a choice of retrieval tools. In 49 tasks the solution has
  the customer use a tool of its own. 88 tasks are graded on the database and 9 on required
  actions, all by code.
- **Voice** for every domain, with real-time providers. Text mode is unchanged and is what
  model cards report.
- **Fixes to 27 airline and 26 retail tasks.** Telecom's 114 tasks, both telecom databases and
  the policies of all three older domains are the same files as before.
- 1.0.1 (22 July 2026) changed only the grading of `banking_knowledge`: scores rose by up to
  9 points and are not comparable across it. 2.0.0 (19 October 2026) adds six languages and a
  new voice benchmark, judges what the agent said with a model, changes the customer model and
  its prompts, and says that its scores are not comparable with 1.x. Cards that name a version
  name 1.0.1.

**Retail in tau3 is the same 114 tasks, corrected, and graded differently:**

| | tau2 retail, as pinned here | tau3 retail (1.0.0 and 1.0.1) |
|---|---|---|
| Tasks, database, policy | 114, from the commit of 3 December 2025 | The same 114 ids, the same database and policy |
| Customer's instructions | | Reworded in 21 tasks |
| Reference actions | | Changed in 7 tasks. One tool added for the agent, `get_item_details` |
| Graded on | The database, and texts the agent has to say, matched as strings in 38 tasks | The database, and in 40 tasks 61 sentences such as "Agent should tell the user the total refund amount is $8,276.23", **judged by a model** |
| Graded by code alone | All 114 | 74 |

The judge is `gpt-4.1-2025-04-14` by default. The string match of tau2 no longer counts in any
retail task.

**Neither pinned harness runs it as the lane needs it:**

- inspect-evals 0.30.0, the newest release, takes retail, airline and telecom from the commit
  of 3 December 2025, which is tau2. Its `tau2_banking` task is tau3's `banking_knowledge`,
  from a commit of 28 May 2026: before the grading fixes of 1.0.1, and with one retrieval tool
  (`grep`) that upstream's leaderboard does not use. Its guide says that its banking results
  are not comparable with upstream's.
- EvalScope 1.16.0 ships a `tau3_bench` adapter for all four domains. It drives the upstream
  package at the tag `v1.0.0`, which is not in the lane's lock file and installs from Git
  only. It needs Python 3.12 or 3.13 and, for text runs too, upstream's voice packages, among
  them `pyaudio`, which needs the PortAudio library and a compiler. Its data comes from a copy
  on ModelScope. **It hands the judging of the 40 retail tasks to the customer model.**

**So tau3 retail cannot be run under the lane's rules,** which ask for grading by code. With
EvalScope's adapter a 4-billion-parameter customer on processors, with thinking off, would
judge 40 of 114 tasks, and no published score is made that way. The 74 tasks that code alone
grades could be run as a panel of their own, but that would be a selection that no card
reports. Moving the pin would take a second EvalScope environment as for AutomationBench, with
the upstream package by commit and the voice packages, a reader for upstream's own records in
EvalScope's output in place of Inspect's log, the customer's server as here, and a decision on
the judge.

**And retail is not what the cards mean by tau3.** Of the 17 releases between 14 October and
24 December 2026 that cite it (see `runtime/capability_index/citations/`), twelve report the
banking domain by name, alone or beside others, three an average of all four domains or "Tau3"
without a domain, and one maker, in two releases, each domain apart. That is the only card
with a tau3 retail score:

| Card | Model | tau3 retail | tau3 banking |
|---|---|---|---|
| openbmb/MiniCPM5-15B-A2.5B (1.0.1, thinking on, its own runs) | MiniCPM5-15B-A2.5B | 81.6 | 27.6 |
| | Qwen3.5-9B | 79.6 | 7.2 |
| | Gemma-4-12B-it | 73.7 | 7.2 |
| | Gemma-4-26B-A4B-it | 75.4 | 12.9 |
| | Qwen3.5-27B | 85.3 | 9.0 |
| | Qwen3.6-35B-A3B | 82.2 | 8.8 |

The card names neither its customer model nor its judge. Retail scores of 74 to 85 for models
of 9 to 35 billion parameters leave no more room at the top than tau2 retail does. Banking
does: the same card's models score 7 to 28. Other cards give 11.6 for a 4-billion-parameter
model and 5.0 for Qwen3.5-4B (nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B), and 20.6 for a
9-billion one and 10.3 for Qwen3.5-9B (internlm/Sage-NCP-Preview-9B-Agent, 1.0.1, BM25 and
grep). The best model on upstream's leaderboard was at 46 after the fixes of 1.0.1. Cards
differ in the retrieval tools they give the agent (`terminal_use`, BM25 with grep, or not
said): Qwen3.5-9B has 7.2 on two cards and 10.3 on a third. So banking scores of different
cards are not one measure either.

**What follows for the lane.** tau2 retail stays. The tau3 domain that cards report and that
has room at the top is banking. It is graded by code and runs offline with the `bm25` or
`grep` tools. Its customer calls tools, like telecom's, so it needs the reader that telecom
needs, and its knowledge base makes requests long. It is not built.
