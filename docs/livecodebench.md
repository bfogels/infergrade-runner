# LiveCodeBench (experimental)

Programming contest problems from AtCoder and LeetCode. The model writes one Python program
for each, and the program is run against hidden tests. Three panels,
`livecodebench-v6-30-v1`, `-90-v1` and `-168-v1`, run in the
[public benchmark lane](public_harness_lane.md) with EvalScope 1.16.0, unchanged
(`live_code_bench`). The harness writes the benchmark's own prompt, takes the code out of the
reply and runs it with its port of the benchmark's own test runner. Runner writes no prompt,
parses no reply and grades nothing.

**Grading means running code that the model wrote, and Runner does that only in a sandbox.**
Each problem's program gets a sandbox of its own, without network and with one folder to write
in: macOS's own sandbox, Linux's own where the machine allows it, or a container. See
[in a sandbox](#in-a-sandbox). Every request has to say that this may happen, with
`"model_code": "runs_in_a_sandbox"`, the only value there is. Without the field these panels are
refused, and no other panel takes it. See [never on the machine itself](#never-on-the-machine-itself).

**These grades are not for a trusted public score.** The benchmark's test runner executes a
program inside the process that holds the expected outputs, so a program can pass its own
problem without solving it, in a sandbox too. Nobody independent has checked the
arrangement here. Every report of a run says so itself, in `grade_integrity`. See
[what a program can reach](#what-a-program-can-reach).

## Use it

```bash
infergrade public-benchmark prepare --harness evalscope --panel livecodebench-v6-30-v1
infergrade public-benchmark prepare --harness evalscope --livecodebench   # only where Linux refuses its own sandbox: builds the container, needs Docker
infergrade public-benchmark run --request-file request.json --output runs/one
infergrade public-benchmark rescore --output runs/one
```

`prepare --panel` fetches one file of 124 MB, which all three panels are drawn from. In the request:

```json
"panel": "livecodebench-v6-30-v1",
"model_code": "runs_in_a_sandbox"
```

- **macOS needs nothing more.** Its sandbox comes with the system.
- **Linux needs nothing more where the kernel's own means are allowed:** namespaces for
  ordinary users and Landlock, as on Ubuntu 22.04 as shipped. Runner tries it once and uses
  it if it works. See [confining a command on Linux](confine_linux.md).
- **Other Linux machines need Docker,** for the run and for `rescore`. Ubuntu 23.10 and
  later refuse their own sandbox as shipped, and so does the inside of an ordinary
  container. There `prepare --livecodebench` builds a container of 1.5 GB on your machine,
  from a base image pinned by digest and the EvalScope lock, with every package checked
  against its digest. Nothing is uploaded. Where the machine's own sandbox works,
  `prepare --livecodebench` builds nothing and says so. Where neither is there, the panels
  are refused with `runs_in_a_sandbox`, and the refusal says why the machine's own sandbox
  was refused. The answer on such a machine is the container, or not to measure coding
  there. Runner never changes a machine's settings and never tells you to.
- **Which sandbox graded a run** is in its report, `identity.harness.sandbox.kind`:
  `macos_sandbox_exec`, `linux_confine` or `docker`. `INFERGRADE_LIVECODEBENCH_SANDBOX=docker`
  uses the container where another sandbox would be used.
- **Context.** The questions have 233 to 1,457 tokens, 530 in the middle, counted with
  `o200k_base` over the two messages of a request, which is another tokenizer than your
  model's. Runner refuses a managed server whose context is smaller than the panel's longest
  question plus `output_tokens_per_item`.
- **Several questions at once,** up to 16 (`concurrency`). The programs are tested after the
  last reply, one at a time, each in its own sandbox, so their time limits see no other load of
  the run. Managed vLLM is refused: nobody has checked these replies against vLLM's log.
- **Time besides the model's.** About 3 seconds for each problem whose program passes, and
  6 more for one that runs out of time. A sandbox adds about 2 seconds for each question in
  the first pass, in which the harness starts a process only to fail a placeholder, and
  about 2 more for each problem in the second, in which the harness is started for that
  problem alone. Measured on an Apple Silicon Mac with a stand-in server whose replies take
  no time: the 30-problem panel in 181 seconds, where one start of the harness for the whole
  pass took 114, and 168 stand-in answers that pass in 955 seconds for both passes and 642
  for the regrade, where one start took 619 and 312. A model's own time comes on top and is
  the same either way.
- **Disk.** A run keeps its panel's rows in its private folder, about 0.3 GB for the whole
  slice, and with a sandbox every answer of the model server twice and two small logs for
  each problem (`private/harness/000` and so on, by the problem's place in the panel).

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
  decoded tests. The panel files pin the file themselves, so the prepared EvalScope folder
  keeps its name.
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
- **A cut-off reply with an earlier fenced block still runs something.** The harness does
  not know which fence opens and which closes. In a reply that holds one whole block and
  is cut off inside a second, the last two fence lines are the end of the first block and
  the start of the second, so the words between the blocks are run as the program. They
  fail. In a reply that is cut off after its only whole block, that block is run, and can
  pass. Both are counted as cut off.
- **Thinking** that the server returns apart from the answer is never searched for code.
  **Thinking that stays inside the answer is.** If a server leaves a `<think>` block in the
  reply's text and the answer after it holds no fenced block, a block inside the thinking
  is the program, and it is run. The report counts replies with such tags
  (`inline_think_tag` for each item). Start the server so that it takes thinking apart.
- **Names that LeetCode offers without an import** are offered here too: the runner puts
  `from collections import *`, `from math import *`, `from typing import *` and 15 more
  such lines before the program, and sets the recursion limit to 50,000. A program can
  import what the harness's environment holds, which includes numpy and sortedcontainers.
- **Tests.** Each test may take 6 seconds. For standard input, the output has to equal the
  stored one line by line, after stripping blank space at both ends, and numbers may differ
  in how they are written. For a method, the returned value has to equal the stored one.
  The first failed test ends the problem.
- **Score:** `acc`, the share of problems whose program passed every test, with one program
  per problem. Benchmarks call this pass@1.

The report adds, beside the lane's usual fields:

| Field | Meaning |
|---|---|
| `model_code` | Where the programs ran: `runs_in_a_sandbox` |
| `grade_integrity` | What the grades are protected against, as yes or no and in words: `own_grade_protected` (never), `other_grades_protected` and `one_sandbox_per_problem` (yes), `independently_checked` (not yet), and `open_points`, the sentences to show beside a score |
| `not_graded_in_the_sandbox` | Only if there are any: problems whose own sandbox gave no grade that could be taken, by reason. Each such item has `sandbox_problem`. A few of them count as not right, more leave no score: see [below](#problems-without-a-grade) |
| `by_platform`, `by_difficulty`, `by_contest_month` | Scheduled, graded and passed problems of each kind |
| `no_code_found` | Replies in which the harness found no code |
| `programs_out_of_time` | Programs that the harness stopped at the time limit. They depend on this machine's speed and on what else it was doing |
| `programs_without_result` | Failed programs about which the harness noted nothing: the process crashed, was killed, or could not be started |
| Each item: `platform`, `difficulty`, `contest_month`, `code_found`, `program_ended` | The same for one problem. `program_ended` is `wrong_answer`, `out_of_time`, `runtime_error` or `no_result` for a failed program, as the harness noted it |

### Problems without a grade

**A grader that cannot test is not a wrong answer.** The harness records a program that it
could not test as a failed one. In a sandbox each problem is graded by a start of the harness
of its own, so Runner takes that failure for what it is: the problem has no grade. The same
holds for a problem whose sandbox gave nothing that could be taken. Its `sandbox_problem` says why:

| `sandbox_problem` | |
|---|---|
| `the_grader_could_not_test_the_program` | The harness says that it could not test the program |
| `program_left_a_process_running` | macOS only: a process outlived the problem's sandbox. Runner ended it, and nothing was read from that sandbox |
| `sandbox_folder_over_limit` | The program filled its sandbox's folder |
| `grading_failed` | The harness ended with an error in the problem's sandbox |
| `grading_left_no_plain_logs` | The sandbox left something else in place of a log |

**Where the line is between "counted as not right" and "no score":**

- **A few problems without a grade count as not right,** and the run keeps its score. This is
  the [lane's rule](public_harness_lane.md#items-without-a-grade) for every benchmark: at most
  one in twenty, which is 1 of 30, 4 of 90 and 8 of 168, and fewer where the score is so near
  0% or 100% that its interval is narrow. The report's `caveats` says how many, why, and what
  the score would be if all of them had been right.
- **More than that, and there is no score** (`too_many_items_without_a_grade`).
- **No score either where the whole pass failed,** whatever the count: if no problem's sandbox
  gave a grade, the run ends with the one reason they share, or `grading_failed`. If two or
  more programs were tested and not one gave a result, because each crashed without a word or
  could not be tested, it ends as `the_grader_could_not_test_a_program`: that says something
  about where they ran.
- **Refused altogether:** a log that speaks of another problem, or a grade for another reply
  than the kept one.

`rescore` compares the grades that the run gave. A problem without one has none to compare. If
a problem that the run did grade gets no grade in the regrade, the regrade ends as
`could_not_run` and names it. That is no other grade, and says nothing against the score.

A run from before each problem had a sandbox of its own cannot be continued or regraded by
this version: the sandbox and the lane's code are part of what a run is.

## In a sandbox

The benchmark's runner executes a program inside the harness's own processes. So the harness
never holds a program outside a sandbox. A run has two passes:

1. **Collect.** A relay stands between the harness and the model server. It passes every
   request on unchanged, keeps the server's whole answer in the run's private folder
   (`private/replies.jsonl`), and hands the harness the same answer with a placeholder where
   the reply was: an empty fenced block. Length, ending and timing stay as the server gave
   them. The harness then tests placeholders. It finds no code in one, and fails it without
   running anything.
2. **Grade.** The unmodified harness runs again, **once for each problem, each time in a
   sandbox of its own,** beside a small server that can only repeat the one kept answer to
   exactly that problem's question. It is given a dataset of that one problem. The
   benchmark's runner tests the real program there. When the sandbox has ended, Runner takes
   that problem's two logs out, and only then starts the next. **These grades are the run's
   grades.**

A report gets its grades and each reply's text from the second pass and its times from the
first, and only if both passes agree on every reply's length and ending and the second saw
exactly the kept text. `rescore` is the second pass again, without a model server, compared
with the first.

**The sandbox is tried before the first question.** Runner starts the harness's own Python
inside it, with a process of its own and a channel to it as the benchmark's runner makes
them, and refuses the run at once if that fails. On macOS it also starts a process under a
sandbox's rules and looks for it, because that search is what a grade taken from a sandbox rests on.

**Stopping and continuing.** A run stopped in the first pass continues from the saved
replies: the harness asks only what it has no reply to, and the relay listens on the port
it had, because the harness continues only against the address it started with. If that
port is taken, the run is refused until it is free. A Runner that was killed while it
wrote an answer leaves half a line in `replies.jsonl`; the next start drops it and asks
that question again. If the harness asked a question twice, the kept answer is the one
whose `id` the harness recorded, not the one that arrived last. A run stopped in the second
pass starts that pass again from its first problem.

**What comes out of a problem's sandbox** is two files: the harness's log of the reply and
its log of the grade. Runner opens them without following a link, takes them only if they
are plain files of a size that the kept replies can explain, and looks at nothing else in
the sandbox's folder. They count for that problem only: a log that speaks of another
problem, or holds more than one row, is refused. A problem whose sandbox leaves anything
else in their place has no grade (`grading_left_no_plain_logs`), the report says which
problem and why (`sandbox_problem`), and [the rule above](#problems-without-a-grade) decides
about the score. If that happens to every problem, the pass has failed.

### What a program can reach

Until each problem had a sandbox of its own, all programs of a pass shared one. A review
asked what a program could reach there. Programs that a test wrote tried it, in macOS's
sandbox:

| | With one sandbox for the pass | Now, with one for each problem |
|---|---|---|
| **The hidden tests and expected outputs of other problems** | All 30 rows of the panel could be read | Its own row and no other. The others' are not in its sandbox |
| **Other problems' programs** | All 30 kept replies could be read | Its own reply and no other |
| **Other problems' grades** | Read and changed. The harness keeps the grades of a pass in a working file beside its logs until the pass ends. The test's program turned ten failures into passes there, the run reported 11 of 30 instead of 1, and nothing noticed | Nothing of another problem is there to read or change. A wrong program's failure stood |
| **The harness's code** | Refused: it cannot be written in any of the three | The same |
| **Its own grade** | **Open.** The program passed without solving anything | **Open, the same** |

**Why a program's own grade cannot be protected here.** The benchmark's runner does not
start a program and compare what it printed. It executes the program's text inside the
process that holds the expected output of each test and that decides the result
(`testing_util.py`: `compile_code` executes it, `grade_stdio` and `grade_call_based` call it
and compare; `evaluate_utils.py`: `_temp_run` passes the result on). The test's program
walked up to the function that called it, took the expected output from there and printed
it. A program could as well write its result itself. No sandbox around that process changes
this, and neither would reading the harness's output instead of its logs, because the
program can write there too. Only a grader that keeps the expected outputs away from the
program would, and that is not this benchmark's runner. A reply does this only on purpose:
it is not what a model writes when asked to solve a problem. But a score here is only as
good as that.

**What it costs.** The harness is started once for each problem instead of once for the
pass, which takes about 2 seconds more for each problem on an Apple Silicon Mac: 67 seconds
on the 30-problem panel and 336 on all 168. See "Time besides the model's" above.

### What each sandbox does

| | macOS: `sandbox-exec` with rules written for the run | Linux's own: namespaces, Landlock and a seccomp filter | A container built by `prepare` |
|---|---|---|---|
| **Network** | None, except one loopback port, where the repeating server listens | None. A network of its own with only loopback | None. The only interface is the container's own loopback |
| **Writing** | One folder, made for the problem and removed after it. Everything else is refused, also when a system service is asked to write | The same folder, and a `/tmp` of its own in memory | The same folder, and a `/tmp` of its own in memory. The rest of the container is read-only |
| **Reading** | The system's own folders, what the harness is made of, the problem's own row and its one kept answer. Nothing else can be opened or listed: not your home folder, not other volumes, not temporary files, not another problem's folder. That a file exists, its size and its dates can be asked anywhere | System folders, what the harness is made of, the problem's own row and its one kept answer. Where a link to the harness's Python leads through another folder, as with a Python that uv installed, that folder too. Nothing else is there | The container's own files, the problem's own row and its one kept answer. Nothing else of your machine is there |
| **System services** | None: no preferences, no launchd, no keychains, no opening of applications, no Apple events, no devices | None are there | None are there |
| **User** | You | You, without any capability | You, without any capability, or `nobody` if Runner runs as root |
| **Limits** | None on memory, processors or processes | 512 processes, 1 GB of temporary files. None on memory or processors | 4 GB of memory for the harness and the programs together, 2 processors, 512 processes, 1 GB of temporary files |
| **The writable folder's size** | Watched, not walled: see below | The same | The same |
| **Other programs** | No signals to programs outside, also not to another problem's sandbox, and no word on what they are | Cannot be seen or signalled | None are there |
| **What a problem's sandbox leaves running** | Looked for when it has ended, and ended by Runner. That problem has no grade. If Runner cannot be sure that all of it ended, the run stops, and the benchmark has no score: see below | Nothing: the sandbox ends everything in it with its first process | Nothing: the container is removed before its logs are read |
| **Python** | The one the harness was installed with, 3.11 to 3.13 | The same | 3.11.18 |

A test's own program tried these in all three: it could write in its folder, and could not
write outside it, list the home folder or reach a listener on the machine. On macOS it and
the system's own tools also asked the services, under the rules of a pass: `defaults write`
made no file, `defaults read` and `launchctl print` said nothing, `launchctl submit` started
no job, `security list-keychains` listed none, and `open` opened no application.

### What a sandbox does not do

- **macOS: the rules name what is allowed, and the kernel is the wall.** Nothing is allowed
  that the rules do not name. What they name: starting programs, which stay under the same
  rules; reading the system's folders (`/System`, `/usr`, `/bin`, `/sbin`, `/opt`,
  `/Library/Frameworks`, `/Library/Developer`, `/Library/Apple`, `/dev`, `/private/etc`) and
  the machine's own description; and asking whether a file exists, how large it is and when
  it changed, anywhere. So a program can learn the names it guesses in your home folder, and
  read what you installed under `/opt`. Memory, processors and processes are not limited.
  Apple calls `sandbox-exec` deprecated. It still ships with macOS 27, and the system and
  other tools still use it. We tried the services listed above and no others.
- **A program can pass its own problem without solving it,** in every sandbox and outside
  one. See [what a program can reach](#what-a-program-can-reach).
- **macOS: a process can outlive its problem's sandbox. Runner ends it, and that problem has
  no grade.** A sandbox ends by ending the harness's process group. A program can start a
  process in a session of its own, which stays. [What Runner does about it](#what-a-program-leaves-running-on-macos)
  is below, with its limits.
- **The one writable folder has no size limit of its own** in any of the three. Runner looks
  at it every two seconds while a problem's sandbox runs and ends that sandbox
  (`sandbox_folder_over_limit`, and no grade for that problem) above 4 GB or 200,000 files. A program that writes faster
  than that can fill the disk first. In Linux's sandbox and in the container, `/tmp` is in
  memory and cannot hold more than 1 GB.
- **The container's 4 GB of memory are for the harness and the programs together.** A
  program that takes them all ends the harness with it, and its problem has no grade.
- **Linux: the kernel is the wall,** in its own sandbox and in a container alike. The
  programs run on your kernel. Keep it and Docker up to date. What Linux's own sandbox
  leaves open is listed in [its own page](confine_linux.md#what-it-does-not-stop): reading
  system folders, using up processors and memory, and kernel bugs.
- **Within its own sandbox a program can reach everything of its own problem:** the folder
  where the harness keeps that problem's logs, the problem's tests, and the repeating
  server, which answers a program that asks it.
- **Time limits depend on the machine,** in a sandbox as outside. The container has two
  processors.
- **Different Pythons.** The same program can pass under one version and fail under another.
  A run's identity names the sandbox, so runs from two kinds are never compared.

If Runner is killed during the second pass, a container or the pass's folder can stay
behind, and on macOS processes that the problem being tested had put in a session of their own. The next start for that run, or its next
`rescore`, removes the container and the folder, or use
`docker rm -f $(docker ps -aq --filter label=infergrade.livecodebench)`. A folder that
cannot be removed stays on record in the run's private folder (`grading.json`) and is
tried again each time, with a warning that names it. It does not end such processes.

### What a program leaves running, on macOS

**Finding it.** What a program starts stays under its problem's sandbox rules. Runner asks macOS,
for every process, whether it is in a sandbox that allows writing in this problem's folder and not
in the folder above. A new name, session or environment does not hide a process from that. Processes
on their way out get five seconds.

**Ending it.** Anything still there is ended, also when the run is stopped, runs out of time or
breaks off with an error in the middle of a problem, and in a regrade:

1. Runner notes which process it is: its PID, and the version that the kernel counts beside the PID.
2. It asks again whether that PID is under this problem's rules.
3. It has the kernel end the process with that PID **and that version**, in one call
   (`proc_signal_with_audittoken`). If the process has ended and its PID went to another one, even
   after step 2, the kernel refuses and nothing is signalled. Runner never signals a leftover by its
   PID alone and never a group of processes.
4. It waits until macOS says that this process has ended, or that its PID belongs to another one. That a
   look finds nothing more is not enough. A process that was seen and is no longer found is not signalled
   again, and counts as running until macOS says otherwise.
5. It looks again, for what the process may have started meanwhile. Only ten looks in a row that
   find nothing count as nothing. There are at most 10 rounds and about 20 seconds.

**What it costs.** The problem has no grade (`program_left_a_process_running`), also when everything
was ended, and nothing is read from its folder. The other problems are tested as usual. Such a reply
counts as not right on macOS, and a run with more of them than [the rule](#problems-without-a-grade)
allows has no score, however often it is continued.

**If Runner cannot be sure that all of it ended,** it stops: also where a look fails, or where Ctrl-C comes
a second time before it knows. It tests no further problem. The benchmark has no score, and the message names
the PIDs, which are then yours to check and end. The run's record has the same sentence. The replies are kept,
and the same command tests them again. **An index run ends there as a whole,** also where it happens in a
regrade: what is left takes processor time and memory from the benchmarks that would come next, and those have
time limits. After a stop in a regrade, the finished benchmark's score is withheld in the report of that call.
In the next index run in the folder it counts again: verified if the regrade ran and matched, and not verified,
which is a mark and keeps nothing out, if the regrade could not run.
See [Stopping and continuing](capability_index_run.md#stopping-and-continuing).

**What this rests on.** `proc_signal_with_audittoken` is in Apple's headers without documentation, and so
is no promise for later versions of macOS. The search uses `sandbox_check`, which is in no header, and
the version comes from a kind of `proc_pidinfo` that only the kernel's source names. So Runner tries
the call on a process of its own before the first question, and again before each grading pass and each
regrade: the kernel has to refuse a wrong version and take the right one. On a Mac where it does not, or
that lacks the call, no program is started, and there is no weaker way. A Mac without `sandbox_check` is
refused before the first question too. We checked this on macOS 27.2.

**What it does not do:**

- A process that hid and ended before its sandbox did is not noticed. It could have changed that
  problem's logs, which a program can do to its own grade anyway.
- A program can start a new process for each one that ends, faster than Runner can end them. In our
  tests Runner saw such a chain in every one of 1,200 looks and stopped the benchmark. No number of looks proves
  that a faster one could not be missed.
- If Runner itself is killed with `kill -9`, nothing ends what a program had left running, and the
  next start does not look for it. Only the experimental worker with `--for-service` does, and
  [holds the machine](unattended_worker.md#the-hold-comes-first) if it finds one.

## Never on the machine itself

Earlier versions also took `"model_code": "runs_on_this_machine"`, which ran the programs as
your user, outside any sandbox. **That way is gone.** The value is refused in one sentence, before
anything is started:

- **in a request,** for a new run and with `--resume`, and with escalating reply limits;
- **in a saved folder,** by `run --resume`, whatever the request says now, and by `rescore`. The
  folder and its replies stay as they are. `rescore` adds only its usual note on why it did not
  run (`rescore-failed.json`). `rescore` has no option that allows it any more.

A job from the Hub has no field for this at all. No environment variable turns the sandbox off:
`INFERGRADE_LIVECODEBENCH_SANDBOX` can only choose the container. There is no switch for tests
either: they play their stand-in programs in a sandbox too.

**Why the benchmark's own guard is not enough.** The harness's `testing_util.py` replaces some
functions before it runs a program, and its own text calls that no security sandbox. We checked it
on macOS, on an earlier version, with a program that a test wrote:

| | |
|---|---|
| **Stopped** | `os.remove`, `unlink`, `rename`, `rmdir`, `kill`, `system`, `fork`, `chdir`, `getcwd`, `chmod`, `chown` and a dozen more are replaced by nothing, as are `shutil.rmtree`, `shutil.move`, `subprocess.Popen` and `quit`. Importing `resource`, `psutil`, `joblib`, `ipdb` and `tkinter` fails |
| **Time** | Each test is interrupted after 6 seconds. A program that swallows the interruption is killed when 7 seconds times the number of tests have passed |
| **Not stopped: files** | `open()` reads every file that you can read and writes or empties every file that you can write. The test's program wrote a file outside the run's folder and listed the home folder |
| **Not stopped: network** | Sockets work. The test's program connected to another program on this machine |
| **Not stopped: programs** | `os.posix_spawn` starts other programs. The test's program ran one. What it starts is not stopped with it |
| **Not stopped: memory** | The harness calls the guard without a memory limit, on Linux and on macOS alike |

The guard is there in a sandbox too, inside it. The sandbox is what holds.

`rescore` runs the saved programs again, in a sandbox as the run did, also in a folder that
someone else made.

**What a matching regrade shows.** The same saved programs got the same grades from the same
grader. It is no second opinion: a program that took its grade without solving the problem takes
it again. See [what a program can reach](#what-a-program-can-reach).

## Before you trust a score

- **It is not a trusted public score.** A program can pass its own problem without solving
  it, and nobody independent has checked the arrangement. See
  [what a program can reach](#what-a-program-can-reach). The report carries this with every
  score, in `grade_integrity`.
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
- **Hidden tests are unpickled by the harness** when it loads the data, outside any sandbox.
  In the pinned file every one of them is a plain string: we read all 175 with a reader that
  refuses anything else.
- **EvalScope has a Docker option of its own for this benchmark, and this lane does not use
  it.** It needs packages outside the lock. Its grader is not the benchmark's runner: it
  offers no names without an import, so a right LeetCode answer that uses `defaultdict` as
  LeetCode allows failed there. And one container served the whole run with a writable
  system, so one program's files changed a later item's grade. We saw both.

## What was verified, and what was not

No model ran in any of this, and no program here was written by one.

- **Every kept item can pass where it is tested.** The dataset has no reference solutions.
  So a stand-in "answer" that hands each stored input its stored output was played through
  a whole run for all 168 items. With one sandbox for the pass,
  which is how this was first built, that was done once in each kind of sandbox. With one
  sandbox for each problem it was done in macOS's. Each time all 168 passed, which is 6,741
  of 6,741 tests, and the regrade gave the same grades. This shows that every input reaches
  a program whole and that every stored output is accepted. It says nothing about time
  limits for real solutions.
- **The whole path, with the real harness and programs that a test wrote**
  (`test_public_harness_sandbox_real.py`, `test_public_harness_livecodebench_real.py`):
  right programs of both kinds pass, also one that uses `defaultdict` and one that uses
  `accumulate` and `inf` without imports, and one whose thinking holds another program. A
  wrong one, a slow one, one that raises and one cut off before its closing fence fail, each
  with the harness's own note. The grades are the same in macOS's sandbox, in Linux's own
  and in the container, and were the same outside one while Runner still allowed that. A run
  is stopped in each pass and continued, and regraded with the same grades. The requests are
  those of plain EvalScope reading the pinned file itself.
- **What a program can reach** (`test_a_program_reaches_nothing_of_another_problem_and_can_still_pass_its_own`):
  a program that a test wrote looks for the other problems' tests, replies and grades from
  inside its sandbox and changes every failed grade that it finds. With one sandbox for the
  pass it found all of them and the run reported 11 of 30. With one for each problem it
  finds its own row and reply and nothing to change, and the run reports 1 of 30: the one
  problem whose program takes the expected output from the grader. On macOS a second test
  starts a process under one problem's rules and tries another problem's folder and
  processes from it: every try is refused.
- **The harness outside the sandbox never held a word of a program.** The test
  looks for its own programs' words in the first pass's logs and finds none. The stand-in
  for an answer is built from named fields only: the answer's id, model name and time,
  each ending, and three token counts.
- **macOS's rules,** with the system's own tools and programs that a test wrote
  (`test_public_harness_sandbox.py`): files, network, signals and the services named above;
  a process put in a session of its own is found after its group is gone and ended, with one that it
  started itself, also when the pass is interrupted, while an unrelated process beside it goes on;
  a signal for the right PID with another version reaches nothing; a problem with such
  a process, with a link in place of a log, with a failed harness or with a folder that
  fills has no grade and leaves no folder, and the problems after it are graded.
- **[Problems without a grade](#problems-without-a-grade) with the real harness,** in macOS's
  sandbox: a program that left a process running cost its own problem the grade, the other
  29 of 30 were graded, the run kept its score and its regrade confirmed it.
- **One sandbox for each problem** ran these tests in macOS's sandbox, in the container
  under Docker Desktop on that Mac, and in Linux's own sandbox inside a Linux container on
  that Mac (kernel 7.0, arm64), which was started without Docker's system call filter,
  because an ordinary container refuses namespaces. There Runner and the harness ran on a
  Python 3.12 that uv installed, reached through a link in `/usr/local/bin`.
- **On Linux machines themselves** only the first arrangement has run, with one sandbox for
  the pass: on rented Ubuntu 22.04 machines (x86-64, kernel 6.8, as root, uv's Python 3.12)
  the two-pass test and all 168 stand-in answers in Linux's own sandbox, and the two-pass
  test in the container, built there in under two minutes.
- **One [problem without a grade](#problems-without-a-grade) with the real harness**
  (`test_a_program_that_leaves_a_process_running_costs_its_own_problem_the_grade_and_not_the_run_its_score`)
  ran in macOS's sandbox: the process was ended in the run and in the regrade, 29 of 30
  problems had a grade, and the run kept its score.
- **Not verified:** any model's replies in this arrangement. One sandbox for each problem on
  a Linux machine itself or on x86-64. The guard on Linux. macOS versions other than 27.
  Whether a program can get out of a sandbox by a way that we did not try. And nobody
  independent has checked any of it.

## Not here yet

- **Linux's own sandbox on Ubuntu 23.10 and later as shipped.** Its lighter level, which
  those systems allow, has no connections even between its own programs, so the harness
  could not ask the repeating server. Grading there needs the container.
- **Windows.** Nothing here runs on it.
- **Several at once with a real model.** The real harness asked 16 at once of a stand-in
  server, with the same grades as one at a time. No model has been asked so.
