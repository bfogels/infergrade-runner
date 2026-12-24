# LiveCodeBench (experimental)

Programming contest problems from AtCoder and LeetCode. The model writes one Python program
for each, and the program is run against hidden tests. Three panels,
`livecodebench-v6-30-v1`, `-90-v1` and `-168-v1`, run in the
[public benchmark lane](public_harness_lane.md) with EvalScope 1.16.0, unchanged
(`live_code_bench`). The harness writes the benchmark's own prompt, takes the code out of the
reply and runs it with its port of the benchmark's own test runner. Runner writes no prompt,
parses no reply and grades nothing.

**Grading means running code that the model wrote.** So every request has to say where that
code may run, in the field `model_code`. Without the field these panels are refused. See
[where the code runs](#where-the-code-runs) before you use them.

## Use it

```bash
infergrade public-benchmark prepare --harness evalscope --panel livecodebench-v6-30-v1
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one
```

`prepare` fetches one file of 124 MB, which all three panels are drawn from. In the request:

```json
"panel": "livecodebench-v6-30-v1",
"model_code": "runs_on_this_machine"
```

- **Context.** The questions have 233 to 1,457 tokens, 530 in the middle, counted with
  `o200k_base` over the two messages of a request, which is another tokenizer than your
  model's. Runner refuses a managed server whose context is smaller than the panel's longest
  question plus `output_tokens_per_item`.
- **One question at a time.** The tests have time limits, so nothing else is asked or tested
  meanwhile. `concurrency` above 1 is refused.
- **Disk.** A run keeps its panel's rows twice in its private folder, 0.3 GB for the whole slice.

## What is in it

- **The problems that release 6 of LiveCodeBench added:** 175 problems from contests between
  4 January and 6 April 2025, the harness's subset `v6`. 112 are from AtCoder and read
  standard input. 63 are from LeetCode and ask for a method of a class `Solution`. Their
  authors call 43 easy, 52 medium and 80 hard. A problem has 2 to 45 tests, 40 on average.
- **Data:** `marianna13/livecodebench_code_generation_lite_parquet` at
  `e70df9620dd54c12afac5e2881355de6f9ece2e9`, the copy that the harness itself reads, one
  Parquet file. The benchmark's own repository, `livecodebench/code_generation_lite`, holds
  JSON lines behind a loader script that the pinned `datasets` library no longer runs. Read
  as plain JSON lines, a contest date becomes a timestamp, and the harness refuses it. We
  compared the two: all 175 rows of the copy equal the rows of the official `test6.jsonl`
  at `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` in every field and in order, and so do the
  decoded tests.
- **Licence:** both dataset cards say `cc` and name no variant. The official loader script
  says "MIT License", and the benchmark's code is MIT. The problems themselves are
  AtCoder's and LeetCode's.
- **Left out: 7 of the 175.** Their statements accept an answer other than the stored one,
  and the grader accepts the stored one only, so a right program can fail. Five accept any
  one of several answers (`abc396_e`, `abc397_d`, `abc398_f`, `arc190_a`, `arc191_c`), two
  accept an answer within an error tolerance (`abc392_d` and LeetCode `3763`). Found by
  reading all 175 statements, before any model ran. The benchmark's own list of errors names
  none of the 175.
- **Kept:** three problems whose judge only ignores letter case (`abc395_a`, `arc192_a`,
  `arc192_b`). The statement names the exact word to print, and a program that prints
  `YES` for `Yes` fails here.
- **Three nested panels.** The 168 ids are ranked by the sha256 of
  `livecodebench-v6-v1:<question_id>`. The panels are the first 30, the first 90 and all 168,
  so each smaller one is the start of the next. The 30 hold 16 AtCoder and 14 LeetCode
  problems, 7 easy, 9 medium and 14 hard. The rule is written in the panel files.

## What the model is sent

Two messages, both the benchmark's own: its system message for general models ("You are an
expert Python programmer…"), and the problem with its format instruction and, for LeetCode,
the starter code. Nothing else is set but the lane's sampler, seed, reply limit and thinking
switch. A panel file holds the digest of both messages for every item, taken from the
unmodified harness reading the pinned file, and a saved reply counts only if its request has
that digest. The harness saves no item id with a reply, because the tests are large.

## How a reply is graded

- **The code** is whatever stands between the last two lines that hold three backticks.
  A reply without two such lines has no code, and fails. That is how a reply cut off
  before its closing fence is graded: it fails, and is counted as cut off.
- **Thinking** that the server returns apart from the answer is never searched for code.
- **Names that LeetCode offers without an import** are offered here too: the runner puts
  `from collections import *`, `from math import *`, `from typing import *` and 15 more
  such lines before the program, and sets the recursion limit to 50,000.
- **Tests.** Each test may take 6 seconds. For standard input, the output has to equal the
  stored one line by line, after stripping blank space at both ends, and numbers may differ
  in how they are written. For a method, the returned value has to equal the stored one.
  The first failed test ends the problem.
- **Score:** `acc`, the share of problems whose program passed every test, with one program
  per problem. Benchmarks call this pass@1.

The report adds, beside the lane's usual fields:

| Field | Meaning |
|---|---|
| `by_platform`, `by_difficulty`, `by_contest_month` | Scheduled, graded and passed problems of each kind |
| `no_code_found` | Replies in which the harness found no code |
| `programs_out_of_time` | Programs that the harness stopped at the time limit. They depend on this machine's speed and on what else it was doing |
| Each item: `platform`, `difficulty`, `contest_month`, `code_found`, `program_ended` | The same for one problem. `program_ended` is `wrong_answer`, `out_of_time` or `runtime_error` for a failed program, as the harness noted it |

If the harness could not test a program at all, it still records a failure. Runner reads its
note and gives such a run no score (`the_grader_could_not_test_a_program`).

## Where the code runs

`"model_code": "runs_on_this_machine"` means what it says. The harness runs each program in
a process of its own, **on this machine, as your user**, behind the benchmark's own guard.
The guard's own text calls it no security sandbox. A model does not have to be hostile for
this to matter: a program that deletes or overwrites the wrong files is enough.

What the guard does, read from the harness's `testing_util.py` and checked on macOS with
a program that a test wrote:

| | |
|---|---|
| **Stopped** | `os.remove`, `unlink`, `rename`, `rmdir`, `kill`, `system`, `fork`, `chdir`, `getcwd`, `chmod`, `chown` and a dozen more are replaced by nothing, as are `shutil.rmtree`, `shutil.move`, `subprocess.Popen` and `quit`. Importing `resource`, `psutil`, `joblib`, `ipdb` and `tkinter` fails |
| **Time** | Each test is interrupted after 6 seconds. A program that swallows the interruption is killed when 7 seconds times the number of tests have passed |
| **Not stopped: files** | `open()` reads every file that you can read and writes or empties every file that you can write. The test's program wrote a file outside the run's folder |
| **Not stopped: network** | Sockets work. The test's program connected to another program on this machine. Nothing but your own firewall keeps it from the internet |
| **Not stopped: programs** | `os.posix_spawn` starts other programs. The test's program ran one. What it starts is not stopped with it |
| **Not stopped: memory** | The harness calls the guard without a memory limit, on Linux and on macOS alike |

The code of the guard is the same for Linux and macOS. We ran it on macOS only.

What Runner adds costs nothing and changes no grade: the harness runs in an empty folder
inside the run's private folder (`private/model_code`), with that run's own home folder, and
with a small fixed environment that holds none of your tokens. A program that uses relative
paths stays in that folder. None of this is a wall.

`rescore` runs the saved programs again, so it works only for a run that carries the field.
**Regrading a folder that someone else made runs their saved programs on your machine.**

## Before you trust a score

- **It is not comparable with published numbers.** Model cards call a row "LiveCodeBench v6"
  and do not say which problems they asked. One card names February to May 2025: 131 of the
  175 problems are from then, 126 of the 168 here, and `by_contest_month` lets you count
  them apart. Here seven problems are left out, the sampler and the thinking switch are the
  lane's, and the published harness is not this one.
- **A time limit depends on the machine.** A right but slow program can fail on a slow or
  busy machine. `programs_out_of_time` shows how many programs ended that way, and a regrade
  on a calmer machine can differ on exactly those.
- **A program that reads its input with `open(0)` fails,** also if it is right. The runner
  replaces standard input and not that.
- **A wrong case fails,** as said above.
- **The tests are what the benchmark stores.** A wrong program that passes them all passes.
- **Hidden tests are unpickled by the harness** when it loads the data. In the pinned file
  every one of them is a plain string: we read all 175 with a reader that refuses anything else.

## What was verified, and what was not

- **Every item can pass.** The dataset has no reference solutions. So a stand-in "answer"
  that returns the stored output for each stored input was played through the harness for
  all 175 items: 175 passed, 7,000 of 7,000 tests. This shows that every input reaches a
  program whole and that every stored output is accepted. It was run through the harness's
  Docker path, which this lane does not use, with the same comparison of outputs. It says
  nothing about time limits for real solutions.
- **The whole path, with the real harness and programs that a test wrote**
  (`test_public_harness_livecodebench_real.py`): right programs of both kinds pass, also one
  that uses `defaultdict` and one that uses `accumulate` and `inf` without imports, and one
  whose thinking holds another program. A wrong one, a slow one, one that raises and one cut
  off before its closing fence fail, each with the harness's own note. The run is stopped
  and continued, and regraded with the same grades. The requests are those of plain
  EvalScope reading the pinned file itself.
- **Not verified:** any model. No program in these checks was written by one. Linux. Managed
  vLLM, which nothing here refuses and nobody has run.
