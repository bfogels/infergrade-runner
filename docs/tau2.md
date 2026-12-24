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
- **The grader makes mistakes.** An independent audit (arXiv 2607.02577) found this
  benchmark's retail grader disagreeing with experts on 11 of 112 conversations: 8 were wrongly
  failed and 3 wrongly passed. We have not repeated that audit.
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
- **Earlier thinking of the agent is not sent again.** The harness's default returns all of it
  with every reply, and a conversation has dozens of replies. Runner passes Inspect's own
  option `--reasoning-history none`, as for SciCode. The setting is part of a run's identity.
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
  see [telecom](#telecom-is-not-built).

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
| `error`, `unfinished` | No outcome. The run has no score |

All but the last two are graded by the harness as the conversation stands.

**200 replies are Runner's limit.** The harness only stops after 100 rounds, and within a round it
lets the agent call tools without end. Runner passes Inspect's own `--turn-limit 200`, which counts
the replies of both sides. The tasks' solutions need at most 14 replies of the agent. No time
limit is set: it would make a score depend on the machine's speed. A run's `wall_seconds`
ends a run, not a conversation.

## Errors do not hide

The harness catches every error inside a conversation, prints a line, and goes on with its
next round. So a request that a server refused becomes a turn that never happened, the
conversation is graded all the same, and the harness's own log reports success. Runner reads
every request of every conversation from Inspect's log and draws the line **at the request**:

- **A request to either model that failed for good gives the conversation no outcome,** and the
  run ends without a score after that conversation. "For good" means that the same request was
  not answered afterwards. Inspect sends a request that failed again, as for BFCL, except one
  that the server refused as too long. And the harness asks the customer the same again in its
  next round. The reason names the server and the cause:

| Reason | What happened |
|---|---|
| `a_conversation_did_not_fit_the_context` | llama-server refused a request of the agent as too long. Start again with more context |
| `a_conversation_did_not_fit_the_customers_context` | The same for the customer. Raise `customer.context_tokens` |
| `the_server_kept_failing_on_one_reply` | Another error for the agent's request, each time it was tried: a time-out, or a reply that llama-server could not parse, such as a broken tool call |
| `the_customers_server_kept_failing_on_one_reply` | The same for the customer |
| `customer_server_exited` | The customer's server went away |

- **A failed request that was answered when it was sent again changes nothing but a count,**
  `failed_attempts`. With sampled replies it means that a model got more than one chance to
  write a readable call.
- **Everything else that the harness swallows stays the model's.** An error inside a tool ends
  the agent's turn. The harness throws the replies of that turn away, and what their calls
  changed in the shop stays changed. So does Runner's limit of 200 replies. Such replies are
  counted as `replies_dropped`, and the conversation keeps the harness's grade.
- A reply that llama-server could not parse counts as the server's failure, although the model
  wrote it, as it does for BFCL.

The conversation in which a request fails for good still runs to its end first, with a customer
that gets no answers. Runner sees a conversation only when the harness has saved it.

**Such a run cannot be continued.** The harness saved the conversation as finished, so a
`--resume` would not ask it again and would end the same way. Start again in a new folder, with
more context if that was the cause. This differs from BFCL, where such a conversation is
asked again.

**A conversation in which the agent was never asked has no outcome either.** A customer model
that says its closing word at once leaves nothing to measure, and the harness would pass such
a conversation whenever the task needs no change. The run then ends after that conversation,
with `the_customer_ended_a_conversation_before_the_agent_replied` and no score. It cannot be
continued either. Use another customer.

## What is recorded

A conversation is one item. It is never split, and an interrupted one starts again from its
first message.

| Field | Meaning |
|---|---|
| `scores.correct` | The harness's grade, 1 or 0 |
| `grading_note` | Why it failed: `database` or `information` |
| `finish_reason` | How it ended, as above |
| `seconds` | **Time per task:** elapsed time of the whole conversation, with the customer's replies and the tools |
| `response_seconds` | Time the agent spent on its replies, summed. The summary calls the total `generation_seconds` |
| `input_tokens`, `output_tokens`, `reply_tokens`, `largest_request_tokens` | The agent's alone: sums over its replies, the length of each, and its longest request |
| `rounds`, `replies`, `tool_calls`, `refused_tool_calls` | How often the customer spoke, how often the agent replied, its calls, and the calls the shop refused |
| `replies_cut_off`, `hit_token_cap` | Replies of the agent that the server cut off at the limit. `hit_token_cap` is also true for a conversation that a limit stopped |
| `replies_dropped` | Replies of the agent that the harness threw away with their turn |
| `empty_answer` | Some reply of the agent had neither words nor a call |
| `failed_attempts`, `gave_up`, `did_not_fit` | Requests to the agent that failed, and whether one failed for good |
| `customer` | The same for the customer, kept apart: its replies, their lengths, its tokens and time, replies cut off at 1,024 tokens, and failed requests. **The customer's tokens are not the model's** and are in no total of the run |

- **No partial sums.** If one reply has no valid time or length, the total of that conversation is null,
  and so is the run's. A reply of the agent without a length is never graded.
- **Nothing is said per reply,** as for BFCL multi-turn: no curve "correct and finished within N
  tokens", and `check-curve` refuses these panels.
- The summary's `conversations` section has the totals, how the conversations `ended`,
  `failed_because_of`, `by_category`, the customer's totals, and `passed_without_a_tool_call`.
- `attempts[].customer` says what the customer's server reported about itself and what its log
  shows. `identity.customer` holds the customer file's digest, its server's arguments and its port.

**The log.** Inspect saves the whole shop database several times with every conversation: 25 MB
as JSON, and it writes the file again after each. So these panels keep Inspect's own compressed
format (`.eval`), and Runner reads it with the harness's own Python, a conversation at a time
and without the database. The log of the 114 solutions is 52 MB.

## Stop, continue and regrade

- `--resume` continues with the harness's own `eval-retry`. Inspect keeps the customer's
  address in its log and reads it back, so the customer's server comes back on the same port.
  A resume with another customer, or other settings of it, is refused.
- `rescore` runs the whole task again without any model server. A local endpoint plays both
  sides: it repeats a saved reply only to exactly the same request of the same conversation. The
  harness runs every tool call again on a fresh shop and grades again, and the grades must match.
  Inspect's own `inspect score` would not do: it grades the database that the log saved, and
  not what the saved replies lead to.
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
- **A dropped turn leaves its changes behind.** See `replies_dropped` above.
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
  stopped after 200 replies and graded. An interrupted run goes on with the customer on its
  port and asks no finished conversation again. A request that either server refuses ends
  the run without a score and with the reasons above.
- On the real llama-server b13368, with a small model on processors: a request with only a
  temperature of 0 gets that model file's own repetition penalty of 1.1, and with the sampler
  named on the command line it gets none and the chain is `logits -> temp-ext -> greedy`. A reply
  stops at `--predict` with the finish reason `length`.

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

## Telecom is not built

`inspect_evals/tau2_telecom` is graded by code as well, but it needs more than panel files:

- **Its customer has tools.** Of the 516 reference actions of its 114 tasks, 393 are the
  customer's. The harness sends the customer 30 tools, the customer model has to call them, and
  its replies can end in calls. The reader here assumes a customer that only talks: it checks
  that the customer is offered no tool, and it has no place for the customer's calls.
- So a stand-in customer would have to play tool calls to verify the tasks, and a small
  customer model on processors would have to make them reliably. With thinking off that is a
  much harder part than a retail customer's.
- A customer that keeps calling its tools is stopped by nothing in the harness. In a trial without
  a limit, a stand-in customer made 2,700 calls in one conversation before it was stopped by hand.
- Its task ids hold characters that Inspect's `--sample-id` reads as patterns, such as
  `[mobile_data_issue]airplane_mode_on|…`. One such id did start a conversation. Whether each id
  selects its own task and no other was not checked.
