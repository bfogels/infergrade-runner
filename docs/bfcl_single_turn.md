# BFCL single-turn (experimental)

One request with tools on offer, and one reply. The model has to call the right function
with the right arguments, or to call none when no offered function fits. Three panels,
`bfcl-single-turn-40-v1`, `-120-v1` and `-360-v1`, run in the
[public benchmark lane](public_harness_lane.md) with Inspect 0.3.298 and inspect-evals 0.30.0,
unchanged. It is the same pinned `inspect_evals/bfcl` task that runs
[BFCL multi-turn](bfcl_multi_turn.md). The harness asks, and grades with the benchmark's
AST checker. Runner writes no prompt, parses no reply and grades nothing.

**The lane treats it as a measurement.** Unlike BFCL multi-turn it is no diagnostic there: its
reports carry no `diagnostic` mark, and `public_harness.headline_reports` accepts them. The
[capability index run](capability_index_run.md#tool-use) asks it only on request, shows it beside the
index and does not count it, because small and large models score too close together on it. The harness authors
write that they went through 100 single-turn samples and found the grades normal. What we
found without any model is [below](#what-we-know-about-the-checker-without-any-model).

## Use it

```bash
infergrade public-benchmark prepare --harness inspect
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one
```

Use `"panel": "bfcl-single-turn-40-v1"`, or one of the other two, and at least
`"context_tokens": 16384`. Runner refuses a server that reports less. Questions are asked one at a time.
Managed vLLM is refused, because Runner starts it without a parser for tool calls.

**Cost.** One request for each item. Played with the benchmark's own answers, the requests of
the three panels hold 18,100, 65,300 and 178,200 input tokens in all, and the largest request
has 2,642. The largest request of all 3,475 items has 6,770. These are counted with
`o200k_base` over a request's messages and tools as JSON, which is another tokenizer than
your model's. The 16,384 tokens leave room for the largest request and a reply of 8,192 tokens.

## What is in it

- **Data:** `ShishirPatil/gorilla` at `dac44e7ac9db5ff26a01ab0c1ec5de5a1e703b7a`, Apache-2.0,
  18 files, 8.2 MB. `prepare` fetches them once and checks each digest. Every run works on a
  fresh copy, offline. A test compares the copy with what the harness downloads itself.
- **Ten categories with 3,475 items,** all with functions in Python syntax:

| Category | What a reply has to do | Items | Left out | In the panels |
|---|---|---|---|---|
| `simple_python` | Call the one function on offer | 400 | 5 | 4, 12, 40 |
| `multiple` | Call the right one of 2 to 4 functions | 200 | 3 | 4, 12, 40 |
| `parallel` | Call the one function on offer 2 to 8 times | 200 | 2 | 4, 12, 40 |
| `parallel_multiple` | Make 2 to 5 calls, choosing among 2 to 4 functions | 200 | 4 | 4, 12, 40 |
| `live_simple` | As `simple_python`, with functions that users contributed | 258 | 23 | 4, 12, 40 |
| `live_multiple` | As `multiple`, contributed, with up to 37 functions | 1,053 | 11 | 4, 12, 40 |
| `live_parallel` | Make 2 to 6 calls, contributed, with one or two functions on offer | 16 | 0 | 4, 12, 16 |
| `live_parallel_multiple` | As `parallel_multiple`, contributed, with up to 9 functions | 24 | 1 | 4, 12, 23 |
| `irrelevance` | Call nothing: the one function on offer does not fit | 240 | 0 | 4, 12, 40 |
| `live_irrelevance` | Call nothing, contributed, with up to 37 functions on offer | 884 | 9 | 4, 12, 40 |

- **Three nested panels.** Within a category the ids are ranked by the sha256 of
  `bfcl-single-turn-v1:<id>`, and the left-out ones are skipped. The panels take the first
  4, 12 and 40 of each category, or all that remain of the two small ones. So every smaller
  panel is the start of each category of the next one, and the largest has 359 items. The
  rule is written in the panel files and was fixed before any model ran.
- **Left out: 58 of the 3,475 items.** In 46 the harness marks the benchmark's own answer
  wrong, and 12 are six pairs of items that send exactly the same request. The reasons are
  [below](#what-we-know-about-the-checker-without-any-model). `live_simple` loses the
  largest share, 23 of 258.
- **Not used:** `simple_java`, `simple_javascript` and `sql`. The `exec_` categories, which
  the benchmark's authors retired and this harness grades without running anything. `rest`,
  which the harness does not run. `live_relevance`, 16 items that pass with any call at all.
  Multi-turn has its own panel. Memory and web search are off.

## What the model is sent

Read from the raw requests of all 3,475 items, with a stand-in server.

- **The item's own messages and nothing else.** 3,376 items are one user message. In 99, all
  from the `live_` categories, the benchmark's item brings more: 91 begin with a system
  message of its own, and 9 hold earlier turns of a conversation, 8 of them with earlier
  replies. One item has both. The harness adds no system message. The panels hold 2, 4 and
  6 items with a system message, and the largest holds one item with earlier turns.
- **The functions go into the request's `tools` field,** with `tool_choice` set to `auto` and
  `"strict": true` on each. The harness writes a dot in a function's name as an underscore, and
  it ends every description with the benchmark's line "Note that the provided function is in
  Python 3 syntax." Four items offer no function at all, and their requests have no `tools`
  field. One of them is in every panel.
- **One request for each item.** No tool is run, no result goes back to the model, and
  nothing of a reply is sent again.

If a server answers a request with an error, the harness asks again, as for multi-turn, up to
9 times in all. llama-server answers with an error when it cannot parse a finished reply, such
as a broken tool call. If a later try works, the item is graded on that try, and
`failed_attempts` counts the tries before it: with sampled replies a model can so get more than
one chance to write a readable call. If no try works, the run ends without a score and the
reason is `the_server_kept_failing_on_one_reply`. Runner has not tried how real chat templates take a
system message or earlier turns.

## How it is graded

By the harness's `bfcl_scorer`, from the tool calls of the one reply.

| Categories | A reply passes when |
|---|---|
| `simple_python`, `live_simple` | It holds exactly one call, and that call matches the answer key |
| `multiple`, `live_multiple` | The same. The key names the function that fits |
| `parallel`, `parallel_multiple` and their `live_` forms | It holds as many calls as the key, and each matches another call of the key. The order is free |
| `irrelevance`, `live_irrelevance` | It holds no call |

A call matches when it names the function, gives every required parameter, and gives each
parameter one of the values the key lists for it. Texts are compared without regard to case,
spaces and the characters `,./-_*^`. A whole number passes where a float is asked for. A
parameter may be left out when the key says so or when its default is a listed value. A
parameter that the key does not have passes only as an optional one at its default.

- **A reply without any call passes the two categories that expect none,** also an empty one
  and one that was cut off before it got to a call. A stand-in that never calls a function
  passes 8 of 40, 24 of 120 and 80 of 359. So read `by_category`, `hit_token_cap` and
  `empty_answers` beside the score.
- **Arguments are never run as code,** and no function is run at all. A test reads the
  harness's source for anything that could run text.
- Arguments that start like JSON and are not JSON count as no arguments, and the harness grades
  what is left. Other text is read as YAML by Inspect and handed to the function's first parameter.

## What is recorded

An item is one request and its reply. The fields are those of a
[multi-turn conversation](bfcl_multi_turn.md#what-is-recorded), without the three that
say nothing here (`user_turns`, `user_turns_scheduled`, `refused_tool_calls`).

| Field | Meaning |
|---|---|
| `finish_reason` | `stop`: the reply ended by itself, in words or with calls. `max_tokens`: the server cut it off at the limit. Anything else gives no score |
| `seconds`, `response_seconds` | The time of the reply. Both are the same, as no tool runs |
| `tool_calls` | How many calls the reply holds |
| `empty_answer` | The reply had neither words nor a call |
| `grading_note` | Why the checker failed it: `number_of_calls`, `function_name`, `no_expected_call_matches`, `missing_parameter`, `unexpected_parameter`, `value`, `type` or `called_without_need` |

The summary's `conversations` section has `by_category`, `failed_because_of` and how the
replies `ended`.

**An item is one reply.** So `output_tokens_per_item` limits an item, reports have the curve
"correct and finished within N tokens", and `compare` and `check-curve` take these panels
like any panel of single questions. `rescore` runs the whole task again with the saved
replies. The endpoint repeats a reply only to exactly the same request. No second,
independent checker is pinned.

## What it does not measure

- **No work in several steps.** The model never sees what a function returns, and never has
  to go on from a result. That is what [BFCL multi-turn](bfcl_multi_turn.md) asks, as a
  diagnostic.
- **No answer in words.** Only the calls are graded. What a model says beside them is
  ignored, and so is what it says when it rightly calls nothing.
- **Python only.** The Java, JavaScript and SQL categories are not in it.

Do not compare these scores with the public leaderboard. A panel is a part of the
benchmark, without the Java and JavaScript categories, and the checker is the harness's
own version of the authors' one.

## What we know about the checker without any model

We played the benchmark's own answer to each of the 3,475 items through the harness: the
first value that the answer key lists for every parameter, and no value where the key says
first that the parameter may be left out. It marked 46 wrong:

- **42 have a parameter that is an object or a list of objects.** For an object the key lists
  the possible values of each field. The harness compares the whole object with that listing,
  so `{"min": 300000}` is not equal to `{"min": [300000]}`. The authors' own checker compares
  field by field.
- **2 have a required parameter for which the key lists no value** (`live_simple_106-63-0`,
  `live_simple_112-68-0`).
- **1 has a key that names a parameter the function does not have,** while the function
  requires another (`live_multiple_964-207-0`).
- **1 has a parameter with an accent in its name** (`live_simple_67-31-0`). The harness offers
  it to the model as `ano_vehiculo` and then looks for `año_vehiculo`.

Twelve more items are six pairs that send exactly the same request. The regrade repeats a
saved reply only to the same request, so it could not tell the two apart. In three of the
pairs the two answer keys also contradict each other: `live_irrelevance` expects no call,
and `live_simple` or `live_multiple` expects one for the same question and functions.

All 58 are left out of the panels. Every item of the three panels passes with the
benchmark's own answer, in a run and in its regrade.

This says nothing about good answers that differ from the answer key, such as another
spelling of a value that the key does not list. No audit of that has been made here.
