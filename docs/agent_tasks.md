# Agent tasks (experimental)

Runs pinned [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1)
tasks against one local model server. Harbor 0.30.0 starts each task in its own
container, its Terminus 2 agent writes every prompt and reads every reply, and the
task's own tests decide whether it passed. Runner picks the pinned tasks, the limits
and the server settings, and counts outcomes. [Pi](#pi-as-the-agent) is prepared as a
second agent and switched off. [Terminal-Bench 4.1](#terminal-bench-41) is built the
same way and has not run yet.

Results stay on this machine. They feed no score and appear in no ranking.

**Needs:** Docker with Compose, Linux on x86_64, Python 3.12 or 3.13, `git`, and free
disk for one task image at a time. Docker needs 4 CPUs and 8 GB of memory for the
largest tasks, and a run is refused at the start if a scheduled task needs more. Apple
Silicon runs these images under emulation, where some tasks fail for reasons that have
nothing to do with the model; the report then says `emulated`.

```bash
infergrade agent-tasks prepare
infergrade agent-tasks run --request-file request.json --output runs/agent-one
infergrade agent-tasks run --request-file request.json --output runs/agent-one --resume
```

```json
{
  "request_version": "infergrade.agent_task_request.experimental_v1",
  "tasks": "sample_12", "trials": 1, "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 65536, "gpu_layers": 99},
  "limits": {"turns_per_task": 100, "output_tokens_per_reply": 8192, "total_output_tokens": 2000000,
             "wall_seconds": 43200, "time_multiplier": 1, "free_disk_gb": 30}
}
```

`tasks` is `sample_12`, `sample_30`, `all` or one task's name. The samples follow a rule
written in `runtime/public_harness/agent_tasks/terminal-bench-2.1.json`: sort by
difficulty, category and hash, then take even steps. No task is left out for its
length, its size or failing on some machine. `protocol` and `server` work as in the
[public benchmark lane](public_harness_lane.md). An attached server must report its
context size, as llama-server, vLLM and SGLang do.

## What is pinned and checked

- Every task by content digest, which Harbor reports back for each run.
- Every task image by registry digest. It is pulled for its task, and this machine's
  images are put back as they were afterwards, except that one you had without a name
  keeps the task's name.
- Harbor and all its dependencies by hash. Its telemetry is off. What Harbor itself installs in a task's container has no
  fixed version: `tmux` for Terminus 2, `curl`, Node and Pi's npm packages for Pi.
- The sampler and the number of generated tokens, from the server's own log.

## Isolation

Generated commands run only inside the task's container. It gets no home folder,
credentials, Docker socket or model server, and no folder of this machine: Harbor 0.30.0
copies files in and out of it.

A small guard container owns the task's network. It refuses private, link-local,
carrier and cloud-host addresses and the public addresses set on this machine, and the
task may not send raw packets. Two gaps remain. **The Internet stays open,** because
every task installs its test tools from there, so a model could look things up. And if
your router forwards a port to this machine, a task can reach that port like any
outsider can. Docker is the only wall between a task and this machine, so use a machine
that holds nothing sensitive.

**Limit the traffic on Linux** with `"traffic_gb": 20` in `limits`. Runner reserves 2 GB before each image
pull and charges the unpacked size of new images. A pull that fails or is stopped keeps its 2 GB booked (`failed_pulls`),
whatever it had moved. That also holds for the small image of the network guard. Once the image is here, its whole size is charged for each failed pull too. A killed Runner leaves the
usage unknown. A thread reads the task bridge's counters on this machine
at least every second (`MAX_GAP`); a longer gap, an unreadable or reset counter, or a network that does not appear
makes the usage unknown, and the run stops with `traffic_cannot_be_counted` for good. When the limit is
reached, the thread removes the task's containers at once (`traffic_limit`); a removal longer than 5 seconds (`CUT_SECONDS`) makes the usage unknown. The step stops early by what
6 seconds at the card's rated speed carry in both directions (`overshoot_bytes`). The time from each task's
last reading to the observed removal of its network is charged at that full rate too (`tails_seconds`);
a network that is not seen removed, or a Docker that does not answer, makes the usage unknown. A task that ended before any network existed,
in whose result the agent did nothing (no turn, no time of execution, no tokens) and which the server never answered,
moved no task traffic: it is an ordinary try without a grade, marked `no_network_seen`. If the agent worked (a finished
setup counts: the agent was installed in a running container) or the server answered without a counted network, during
the try or in replies the log shows later for it, the usage is unknown for good.
The rated speed adds up every card that is not known to be down: only a carrier of 0, a card that is switched off or one
the kernel calls down is left out, and a card whose state cannot be read counts. If the cards cannot be listed at all,
there is no rated speed and a run with a traffic limit does not start. A try whose grade was read but could not be proven (the server log shows fewer tokens than the agent
reports, the log cannot be read, or an attached server went away or changed) is kept in `set_aside` with its
grade and `unproven`, and the run stops for good: running the task again could give the opposite grade. The
same holds for a Runner killed after it read a grade, found from the trial folder at resume. A task whose Runner was
killed runs again only on proof that its earlier try had not ended: every folder that could hold a result is listed, and every file there
read, with any error stopping the run instead (`earlier_try`). Only regular files of the shapes Harbor writes count,
and no link is followed; a folder or result the Runner once saw for the try (`trying.seen`), and that is gone, is never
proof of an empty try, nor is a missing job folder or trial folder for a try the server already answered (Harbor makes
both before the agent asks anything). The Runner notes the job folder, a trial folder, a result and a test listing as it
sees them. A result that was seen must be read and graded in the same pass; its name in a listing is no grade. Tries
already on record were read when they ended and are not judged again when a later try is recovered.

The first read of a try, right after Harbor ends, is the same strict read (`read_trial`), with the same evidence: what
the Runner saw of the try, and whether the server log shows replies for it. If it cannot tell (a file or folder that
cannot be listed or read, a link, a half-written or oddly shaped file, two results, a job or trial folder missing
although the server answered, rewards without their verifier folder, a pass without its test listing, something seen
and gone), nothing is recorded as "no result": the run stops with `a_trial_could_not_be_read`, the try stays in
`trying`, and the next `--resume` reads it again, exactly as after a kill. A run whose traffic is already unknown for
good keeps saying `traffic_cannot_be_counted` instead; it stays stopped either way. A grade found then is final and unproven, so that run stays incomplete; no grade found
then records the try with the ending that Harbor wrote. Only a try that had not ended is an interrupted one
(`interrupted:a_trial_could_not_be_read`), which runs again. With a traffic limit the
usage is unknown after such a stop, as after a kill. Files that stay unreadable keep the run stopped for good; that is
meant, because a rerun could replace a grade that is there. The task's test listing is read only where it decides: when
the result names a reward for an agent that took a turn. Missing beside a reward of 0, right after Harbor ended and
never seen by the Runner, it means `tests_did_not_start`; missing beside a reward of 1, missing later, unreadable, or
of another shape, it is not known. Harbor 0.30.0 writes `result.json` once, in place, at the very end of a trial; a
half-written one needs a hard kill within about a millisecond of that write. Stopping on it is right.

**What was asked for is checked against what ran.** The Runner keeps a digest of each try's `job.json`, made before Harbor
starts. A result counts only if that file is unchanged and Harbor's own lock and result name the same agent, version,
model, address, options, time limits, task and guard file, with nothing added. Otherwise the run stops with
`a_trial_could_not_be_read`. Harbor writes its lock from the job file, so this finds files of another run or a changed
job file. It cannot show what the agent's code did with a setting.

**Two losses that cost a grade.** A grade on disk is protected against files that cannot be read, and against
anything that is gone although the Runner saw it or the server log proves it. Two losses read, in the files this lane
looks at, exactly like honest endings:

1. `result.json` removed before the Runner ever saw it (it looks once a second while Harbor runs, and once more when
   Harbor ends) reads as Harbor ending without a result: `no_result`.
2. `ctrf.json` removed beside a reward of 0 before the Runner ever saw it reads as `tests_did_not_start`.

In both the task stays without a grade, and so does the run. Neither can earn a second answer: a task runs again only if
the model never answered in its first try. Until 22 December 2026 it did run again, so a lost failure could become a pass.

The next two points come from Harbor's source at tag v0.30.0. Its real command line was watched with a stand-in for
Docker, not with a container.

- **A program that the agent leaves running can change what the tests report.** The tests run in the agent's own
  container (Harbor's shared verifier). They write to `/logs/verifier` there, and Harbor copies that folder out once they
  are over. Until then such a program could delete `ctrf.json`, which costs the grade, or write `reward.txt` and
  `ctrf.json` itself. Nothing has to be left running for this: files, tools and settings that the agent changed in its
  container stay as they are for the tests. Harbor removes only the two reward files first. A `ctrf.json` from before the
  tests is copied out too, and is taken for theirs. So the agent can change a result in both directions. That is upstream of this lane: the lane reads what Harbor copied and cannot tell who wrote it. For
  the same reason the Runner never waits for a pipe or follows a link in these folders.
- **`result.json` is not open to the container.** Nothing of the trial's folder is mounted, and Harbor writes this file
  once, after the environment has stopped.

The report carries the server log's own total (`summary.server_log_output_tokens`) beside the tries' total. After the
server has stopped, its whole log is read once more, and only once: that one count is charged, decides whether the
run is complete and within its token limit, and is the one shown. While the log cannot be read, the run cannot be
complete and nothing is changed. Every limit, the log included, is checked again after a task's image was fetched
and before Harbor starts, and only then does that try's token count begin. An interrupted try is
kept in `set_aside` with its time and server tokens, marked `interrupted`, and does not use up the task's
one more try. `cut_short_after_replies` counts those in which the model had begun to answer, or may have. The server logs
no reply that was cut, so a try in which the agent had started counts here even if no reply is on record.
`free_disk_gb` is checked for the output folder and for the disk with Docker's images.

Names are looked up through public DNS servers (1.1.1.1 and 8.8.8.8). Where a network
blocks those, tasks do not start.

## Outcomes

| Ending | Counts as |
|---|---|
| Tests ran after the agent finished or used all its turns | Passed or not passed, as Harbor wrote it, with the test listing's own `test_counts` and the same counted from its rows, `test_rows`. A 0 stands also with 0 tests, because an agent can break a file that the tests import. `terminal_was_gone` says that the agent ended only because its terminal was gone. The model can have closed it, or one Docker command failed at the start of a turn. Nothing tells the two apart, so the grade stands |
| Tests ran after the agent ran out of time, and it had asked the model | Passed or not passed, shown as `out_of_time` |
| `time_ran_on_without_the_agent`: the same, but the agent's time is 30 seconds or more over its limit | `ungraded`, whatever Harbor wrote. Harbor's clock runs on while the machine sleeps, so the agent had less than its time. How long it was awake nobody knows: `agent_seconds` is null, and `harbors_clock_seconds` is what Harbor's clock says. A clock that jumped or a Docker that needed that long to stop the agent looks the same. Nothing runs again |
| `out_of_time` without any request to the model (`never_asked`) | `ungraded`: nothing of the model was tested. It gets its one more try, unless the server's log shows a request (`replies_without_an_end`): then one of the two records is wrong, and nothing runs again. `requests_begun: 0` says that Terminus 2 had counted a turn and then hung before it asked. If the log cannot tell, a counted turn alone brings neither a grade nor another try |
| `the_tests_show_no_pass`: Harbor wrote 1, but the task's own test listing shows a failed test, or none that passed, or its counts and rows disagree | `ungraded`, with `test_counts` and `test_rows`. Nothing runs again. The pinned tasks write 1 only if pytest ends without a failure, so somebody has to look at the files |
| `tests_did_not_start`: the test tools could not be installed | `ungraded`. The benchmark itself writes 0 here. `tests_lost_to: package_lock` says that a package install was still running, most likely the agent's own |
| `no_reply_on_record`: the agent ended by itself, and nothing shows a reply | `ungraded`, whatever Harbor wrote (`harbor_wrote`) |
| `the_agent_recorded_no_reply`: the same, but the server's log shows a reply, or cannot be read | `ungraded`. No second try, unless the log can be read later and shows no reply |
| `stopped_after_the_agents_work`: a stop or a kill when the agent was done, before or during the tests | `ungraded` |
| Anything else: container or Harbor failure | `ungraded`, so the run gets no score |

**A missed deadline stays visible.** Each try that left a result has `agent_out_of_time`, also if it got no grade, and the
summary counts the scheduled trials with such a try. Null means that another error hides it. A try that was cut short or left
no result does not have it, unless Harbor had written the deadline down before a kill. The try's time and tokens stay too. On 21
December 2026 a model on a Mac ran `apt-get install` until its 900 seconds were over. The tests could not get the package
lock, none ran, and Harbor wrote 0. That is a missed deadline and no grade, not a failed task.

There is no score unless every scheduled task was graded. Nothing is retried within a run. With `--resume`:

- **A try that ended without a grade runs again once, only if the model never answered in it:** the container did not
  start, or the server's log shows no reply. An attached server has no log here. Then an error, no token and no second
  turn in the agent's own record have to show it, which is weaker.
- **A model that answered had its turn,** whatever then took the grade: its deadline, the package lock, a network that
  failed under the tests, tests out of time or a lost result. A second answer could pass where the first had failed. So the
  task stays without a grade and the run without a score. Start a new run for a new answer.
- **A try that was cut short runs again from scratch,** as Harbor's own resume does. That is a stop, a limit or a kill
  while the agent still worked. If the agent was done, the try counts as ended, also if no test had run yet. A stop removes
  the containers, and Harbor then writes down the command that failed, not the stop. So the times decide: the try was cut
  short only if both its error and the end of the agent's work came after the removal. A shutdown signals every process at
  once, so there an agent that ended by an error or without its terminal is cut short from the signal (SIGTERM) on. A SIGTERM to
  Runner alone looks the same to it. After a
  kill Harbor calls the try cancelled, and its own traceback says whether it still waited for the agent. After a power cut there may be no result.
  Then the list of artifacts or a written error shows that the agent was done, because Harbor writes them after its work.
  An error from the setup of the container shows that no agent began, and an error that the agent's part wrote after the removal
  is the removal's doing. If the program that holds Harbor was killed itself, the run stops as `harness_failed`.
  The task's own commands can cause a stop too, by filling the disk or the memory.
  **A cut try gives the model a new attempt at that task.** `cut_short_after_replies` says how often, and two runs are
  comparable only if you look at it. After the run's own time or token limit nothing is left for a new attempt.
- **A try that could not be read yet** is in neither list. The summary then says `pending_tries: 1`, and its totals are
  null.

A graded task is never repeated. Repeating until something passes would inflate the
score, so a task that stays ungraded leaves the run without one. The summary shows
`run_again` and `tries_used_up`, and `set_aside` lists the first tries. The files of
every try are kept under `private/`. The summary counts turns, unreadable replies and
tokens from every try. Only the graded try can earn credit. If one try does not say, the total is null, and
`<name>_at_least` beside it has the sum that is known.

A new run needs an empty output folder, and nothing already in a folder is deleted.

**Time per task** is `time_per_task`: median, 95th percentile, longest and total time the
agent worked on a task. With fewer than 20 tasks the 95th percentile is the longest. Each
trial counts on its own. It covers waiting for replies, thinking, commands and repeated replies.
It leaves out setup (`setup_seconds`) and tests (`test_seconds`), which each trial lists. A
first try that had to be run again counts toward its task. So does a try that you, a limit, a kill
or a lost server interrupted, with its whole time, setup included, because nothing else is known of it.
Nothing is saved while Runner carries out a stop, which can take half a minute. If Runner is killed in that time, the try has
no time, and `wall_seconds` is too low by these seconds. Only if a try's time was not recorded does the report mark `time_per_task.partial` true and leave
`total_seconds` empty. Then use the times only to describe the recorded tries. A task without a time shows up
in `without_a_time`, and then there is no total. `passed_in_time` counts the passed tasks whose agent finished before
the task's time limit, which `time_multiplier` stretches.

`unreadable_replies` counts replies the agent could not parse. A high number points at
the model's output format more than at its skill. It is only a hint: it comes from the agent's trajectory files, and the task's
container can add or replace files in that folder. No grade depends on it. It is null if Harbor broke off.

Ctrl-C or a reached limit stops the run and removes its containers. After a kill or a
closed terminal they can stay behind until you run `--resume`.

## Limits of this version

- Harbor has no token limit per task. `total_output_tokens` covers the whole run, and a
  run that passes it gets no score, even in its last task. An attached server has no log
  to count from, so there the agent's own count is used, and only between tasks. That
  count is a minimum, so rely on `wall_seconds` there. If an agent had started and its try ends without any count,
  also because you stopped it, Runner was killed, or the container failed, the run ends
  as `output_tokens_unknown` and cannot go on.
- `token_limit_kept` follows from the counts, whatever stopped the run. True: every token is counted, and with the most
  that uncounted replies can have been the sum is still within the limit. False: the known tokens alone are over it. Null:
  nobody knows, also because an agent received more tokens than the log shows. With an attached server it is true only if no agent ever started.
- A run on an attached server can be resumed only if the server identifies its build,
  model and chat template, as llama-server does. vLLM and SGLang do not, so finish such
  a run in one go. A change that the server reports ends the run. A model swapped under
  the same name without any sign of it cannot be noticed, so do not touch the server.
  The label is only what your request says. `lists_the_named_model` in `reported_server` says whether the server's own
  list has the name you gave. False means that another model may have answered. Null means that the list could not be read.
- **Keep the machine awake.** Runner does not prevent sleep. A deadline that passed meanwhile costs the grade, and so the
  run its score.
- **A server that hangs looks like a slow model.** Runner sees at once if the server that it started ends. It does not see
  one that stays open and answers nothing, for example after a fault of the graphics driver. The task then counts as not
  passed. So look at each `out_of_time` with `replies_without_an_end`.
- A run goes on only with the same Runner code. Do not update Runner between a stop and `--resume`.
- **Three counts, and none is complete.** `server_output_tokens` comes from the server's log and is the best number. It
  leaves out a reply that broke off. `output_tokens` is the agent's own count, which also leaves out replies cut at the
  length limit. It is a total only if both counts agree in every try, no try missed its deadline and no reply broke off.
  Otherwise, and with an attached server once an agent has started, it is null. `unlogged_tokens_at_most` is the most that replies without
  a count can have been. It is null where nobody knows that: with an attached server once an agent has started, and for good if the server's log lost lines.
- **What is charged for replies without a count.** A server that Runner started handles one request at a time, and
  Terminus 2 has one request on its way. So each of its tries that did not finish normally (a timeout, a stop, a kill, a
  failed container) is charged one reply of the maximum length. Both agents can ask again by themselves after a reply that
  broke off. So each request that the server's log shows as begun and not as ended is charged, and with Pi each one that
  the gate saw. A prompt that the server refused as too long has ended. An end without its own beginning is charged too,
  because then lines are missing from the log. If the log cannot be read when a try ends, all this is made up for at the
  first good read. Until then `output_tokens`, `unlogged_tokens_at_most` and `token_limit_kept` are null. A reply of an earlier try that the server finishes during the next one is no answer to that next task.
  Its tokens stay with the later try, which then gets no grade and no second try if it never asked anything itself. After a kill one more is added, because the gate could not write down the last one. A program in the task's
  container can ask Pi's gate for a longer reply than the run's limit. Then the longest one that was asked for is charged,
  up to the server's context. This counts toward `total_output_tokens`.
- With Terminus 2, the client timeout for one reply is at least two hours
  and extends past the whole run's `wall_seconds` limit. Runner or the task ends the wait
  before the client could time out and ask again. The task and run limits stay in force.
- The server keeps earlier prompts cached, unlike in the other lanes, because an agent
  sends its whole history again every turn.
- The server's context must be at least 16,384 tokens larger than the longest reply.
- A run can be resumed only on the same machine: GPU names, driver, CPU count and
  Docker's architecture are compared.
- **Not fixed or compared:** the test tools that the benchmark downloads while it runs,
  other load on the machine, and whether the model obeyed the thinking switch. Any of
  them can move a score.
- A longer `time_multiplier` makes results incomparable with published ones.
- 12 tasks measure cost. They say almost nothing about quality, and 30 say little.
- Terminal-Bench 4.1 has [its own limits](#terminal-bench-41): it has not run, its tests' container is outside
  the guard, and 14 of its tasks are left out.

## Terminal-Bench 4.1

**Built, and not run.** Everything below is tested with stand-ins: no task of 4.1, no container and no model ran.
The first thing to do on a Linux machine is the [check with the tasks' own solutions](#check-the-tasks-first).

[Terminal-Bench 4.1](https://github.com/harbor-framework/terminal-bench/releases/tag/v4.1.0) (3 November 2026) is
another set of tasks than 2.1: 66 harder ones, each with eight hours for the agent. Scores of the two do not compare.
Add `"benchmark": "terminal-bench-4.1"` to a request. Without it a request runs 2.1 as before.

```bash
infergrade agent-tasks prepare --benchmark terminal-bench-4.1     # also downloads 460 MB of task files
infergrade agent-tasks oracle --benchmark terminal-bench-4.1 --tasks sample_6 --output runs/tb4-solutions
infergrade agent-tasks run --request-file request.json --output runs/tb4-one
```

```json
{
  "request_version": "infergrade.agent_task_request.experimental_v1", "benchmark": "terminal-bench-4.1",
  "tasks": "sample_6", "trials": 1, "protocol": "paired_v1",
  "model": {"label": "my-model-q4", "path": "/models/m.gguf", "sha256": "<sha256>"},
  "server": {"mode": "managed", "binary": "/path/llama-server", "binary_sha256": "<sha256>",
             "context_tokens": 65536, "gpu_layers": 99},
  "limits": {"turns_per_task": 100, "output_tokens_per_reply": 8192, "total_output_tokens": 6000000,
             "wall_seconds": 36000, "time_multiplier": 1, "free_disk_gb": 60}
}
```

### What is pinned

- **The release's own task files.** Upstream publishes each release as an archive in which every task names its
  images by digest. Runner downloads that archive from the release page on GitHub, checks its sha256, and unpacks
  only plain files and folders. Before a run, each chosen task's files are hashed the way Harbor hashes them and
  held against the pinned digest. Harbor reports the same digest for every trial, and a result with another one is
  refused. The repository itself holds the same tasks with Dockerfiles instead, which would be built on your machine.
- **Two images for each task, by registry digest:** the one the agent works in and the one its tests run in. Both
  are fetched before the task and removed after it, if they were not here before.
- Harbor, the agent and the guard, as for 2.1.

### Which tasks

`tasks` is `sample_6`, `sample_12`, `all` (52 tasks) or one task's name. The rule is written in
`runtime/public_harness/agent_tasks/terminal-bench-4.1.json`: sort the 52 tasks by category and hash, take 12 at
even steps, then 6 of those 12 the same way. The 12 reach all seven categories.

14 of the 66 tasks are left out, each named with its reason in `left_out`, and a request for one is refused:

- **3 need a GPU** (upstream asks for an H100). Upstream leaves the same three out of its own CPU set of 63.
- **11 start other containers beside their own**, such as a database or a load generator. The guard gives a task's
  container a network of its own that refuses every private address, and the other containers are at private
  addresses. Running them needs a guard that lets a task's own containers talk to each other and nothing else.
  Nobody has built that. Six of the nine Operations tasks are among the 11, so that category is thin here.

No task is left out for its size. `sample_6` needs Docker with 8 CPUs and 8 GB of memory, `sample_12` and `all`
8 CPUs and 16 GB, beside what the model server needs. A run is refused at the start if Docker has less. One task
asks for 50 GB of disk.

### The agent's time

Upstream gives the agent eight hours for every task. Here it gets **one hour**, through Harbor's own option
(`max_timeout_sec` in the job file). `"agent_seconds_per_task"` in `limits` sets another limit, from 60 seconds
up to the full 28,800. The report names the limit that was in force and lists `agent_deadline` under
`changed_by_runner`.

A task whose agent is stopped at the hour is not thrown away. Harbor runs the task's tests on what the agent left,
as it does after eight hours, and the result counts: passed or not passed, shown as `out_of_time`. `time_multiplier`
stretches the hour like any other deadline. The tests keep their own time limits, from one minute to two hours.

### What differs from 2.1

- **The tests run in a container of their own.** Harbor copies the agent's work out, stops the agent's container
  and starts a fresh one from the tests' image. So a program that the agent left running can no longer change what
  the tests report, which it can in 2.1.
- **That container is outside the guard.** Harbor starts it without the guard's file. Some tasks compile and run
  the agent's code there, with the Internet and private addresses open, this machine's network included. Two
  tasks ask for no network at all in that container, and Harbor's own switch gives them none. Docker is the only
  wall. Run 4.1 on a machine that holds nothing sensitive and sits on no network that does. The report says
  `tests_container: its_own_without_the_guard`.
- **No traffic limit.** That container's traffic is not counted, so a request with `traffic_gb` is refused.
- **Cleaning up.** The tests' container carries no label of the run. Runner finds it by the name Harbor gives it,
  made from the trial's name, and removes it after a stop and at `--resume`. That name is read in Harbor's source
  and was never seen in a run.
- **Terminus 2 only.** A request for Pi is refused.
- **A pass needs the same proof as in 2.1:** a reward of exactly 1 and a test listing with at least one passed
  test, none failed and counts that add up. The tasks of 4.1 write that listing from their own checks, not always
  with pytest. Whether every task's listing has this shape when it passes is what the check below finds out.

### Check the tasks first

Upstream recommends running the tasks' own solutions before any model, five times each, to see that the tasks work
on your machine. `agent-tasks oracle` does that with Harbor's `oracle` agent in the place of Terminus 2: the same
pinned files and images, the same guard, the task's own time limits, one task at a time, and no model server.

```bash
infergrade agent-tasks oracle --benchmark terminal-bench-4.1 --tasks sample_6 --output runs/tb4-solutions --times 1
```

A solution passes only if a model's run would have passed with the same files: Harbor reports the pinned digest,
the tests ran in their own container, the reward is 1, and the test listing bears it out. `report.json` has a row
for each run with these four answers and `not_passed` with the tasks to look at. A task that does not pass here
cannot be passed by a model here either, so leave it out of any conclusion, and report it upstream if the solution
itself failed. It works for 2.1 too.

### Context, and why a run takes hours

Terminus 2 sends its whole history again with every turn. The server that Runner starts keeps earlier prompts
cached, so each turn costs the new part only: the last reply and what the terminal printed. A published
measurement counted 8 to 17 million input tokens for one task of 4.1 with models of this size. Nearly all of
those are read from the cache here.

When fewer than 8,000 tokens are free beside one full reply, Terminus 2 hands over to itself: three more requests
(a summary, questions about it, answers), then it goes on with the summary in place of the history. The first
request after that reads its whole prompt anew. With a context of 65,536 and replies of up to 8,192 tokens that
happens at about 49,000 tokens of history. With 32,768 it happens at about 16,000, every few turns, and much of
the hour goes into summaries. So give 4.1 a context of 65,536 or more. Terminus 2 counts tokens with a general
tokenizer, not the model's own, so the point is approximate. If the server refuses a prompt as too long,
Terminus 2 drops its last messages and summarizes. All of this is read in Harbor's source.

Nothing here keeps a task short except the hour and the turn limit. Expect a run to take close to an hour for each
task, plus its images and its tests: about 6 to 8 hours for `sample_6`, 12 to 15 for `sample_12`, and more than
two days for all 52. These are estimates. Nobody has timed a task here.

### Not comparable with published scores

Published scores of 4.1 come from all 66 tasks or the CPU set of 63, eight hours a task, three to five tries a
task, and another agent. The leaderboard asks for five tries and no changed time limit. One measurement service
uses mini-swe-agent 3.1.0 with up to 500 steps and three tries. A run here has 6, 12 or 52 tasks, one try, one
hour, 100 turns of Terminus 2, replies of up to 8,192 tokens and a quantized model. It answers how one setup
does against another on this machine, and nothing about a model card's number.

Scores published for models of about 30B run from 0 to about 35 percent under the easier conditions. On six tasks
one task is 17 points. For models much smaller than that, expect no task to pass.

## Pi as the agent

**Switched off.** Nobody has run Pi in this lane yet. The steps below are written and tested with stand-ins only: no
container, no Pi and no model ran. A request for Pi is refused unless you add `--rehearsal`, and a rehearsal never gets a
score. Terminus 2 stays the default and runs exactly as before if a request names no agent.

```json
"agent": {"name": "pi", "version": "1.10.0", "shown_model_name": "Example-9B"}
```

The agent changes results a lot, so it is part of a setup like the model file. Never compare a Pi run with a
Terminus 2 run as if only the model differed.

- **Harbor's own Pi class runs it.** It writes every prompt, installs Pi from npm in the task's container for every task
  and starts it. Runner fills in options that Harbor has and changes no prompt, task file or test. Only version 1.10.0 is
  accepted. Its dependencies are not pinned, so two runs a week apart can differ.
- **What Pi cannot take is refused:** a turn limit (Harbor would add a sentence to Pi's prompt), an attached server (Pi
  sends no sampler settings, so the server has to be started with them) and a context under 56,384 tokens (Pi summarizes
  when fewer than 16,384 are free and keeps the last 20,000).
- **Pi writes the model's name into its prompt.** So give the plain name, the same for every file of a
  model. Common names of quantizations and file types are refused. That list cannot be complete, so check the name yourself.
- **The sampler, seed, reply limit and thinking switch are the server's defaults.** The run is refused if the server's
  own rendering of a prompt shows another thinking switch than asked for, and a grade needs the sampler in the server's log.
- **Pi runs inside the task's container and gets one way out to the model.** A relay in its own container passes one
  address to one socket on this machine. The Runner's gate behind it takes only chat requests for this model with this
  try's key. It has no other target, and the guard still refuses every private address. No container gets a home folder,
  a Docker socket, a host port or more rights. This needs Docker on Linux.
- **A grade needs proof that nothing of the model was handed over during the tests.** Harbor does not stop a late Pi, which could otherwise
  work on while it is tested. The gate closes at the deadline and when Harbor goes on. Because that signal can come late,
  the time at which the gate last passed on a part of a reply is compared with the time at which Harbor started the tests.
  If it is not earlier, or one of them is unknown, the grade stays unproven and the run ends. This cannot show when Pi
  read it: a program that reads late can find an earlier part in its buffer.
- **The gate writes down numbers, known words and digests,** never a prompt, a reply or another text. Tokens of a reply
  that was cut are never counted as zero.
- **Each request names Pi's version.** The report repeats it as `version_seen`. Pi says this itself, from inside the task's
  container. If a request names another version, the grade stays unproven.
- **The gate takes 16 requests at once** of up to 8 MB, and 64 connections that have not sent a whole request. Beyond that
  the oldest idle one is closed, so that a task's program cannot use up Runner's open files. After 20,000 requests in one
  try the gate closes. A program that floods the gate or holds all 16 places can still keep Pi out. Then the try ends
  without a grade.
- **The path of the temporary folder must be short,** because a socket's path has a limit of about 100 characters. Runner
  checks it before a run starts. If it is too long, set `TMPDIR` to a shorter folder.
- **Pi reports success even if its last call to the model failed.** Then its session file says so, and the try gets no
  grade (`agent_stopped_on_an_error`).

## The conditions of a run in one place

The report's `protocol` names the benchmark and its digests, harness, agent, engine, model, machine, trials per task, sampler, thinking, context,
turns, retries, network and load, each as asked for or as seen. Null means unknown or not observed. It never means zero,
off or as asked. For example, nobody can see whether a model obeyed the thinking switch, and Harbor only repeats which
version of Pi it was asked for. `another_benchmark_at_the_start` covers every start of the run: a start that finds one is
refused, and null means that at least once the list of programs could not be read, or only half of it.
