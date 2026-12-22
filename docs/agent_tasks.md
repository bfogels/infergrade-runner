# Agent tasks (experimental)

Runs pinned [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1)
tasks against one local model server. Harbor 0.30.0 starts each task in its own
container, its Terminus 2 agent writes every prompt and reads every reply, and the
task's own tests decide whether it passed. Runner picks the pinned tasks, the limits
and the server settings, and counts outcomes.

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
- Harbor and all its dependencies by hash. Its telemetry is off.
- The sampler and the number of generated tokens, from the server's own log.

## Isolation

Generated commands run only inside the task's container. It gets no home folder,
credentials, Docker socket or model server. It can see the path of the output folder,
because Harbor shares its log folder with the container.

A small guard container owns the task's network. It refuses private, link-local,
carrier and cloud-host addresses and the public addresses set on this machine, and the
task may not send raw packets. Two gaps remain. **The Internet stays open,** because
every task installs its test tools from there, so a model could look things up. And if
your router forwards a port to this machine, a task can reach that port like any
outsider can. Docker is the only wall between a task and this machine, so use a machine
that holds nothing sensitive.

**Limit the traffic on Linux** with `"traffic_gb": 20` in `limits`. Runner reserves 2 GB before each image
pull and charges the unpacked size of new images. A thread reads the task bridge's counters on this machine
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
same holds for a Runner killed after it read a grade, found from the trial folder at resume. A task runs again only
on proof that its earlier try left no grade: every folder that could hold a result is listed, and every file there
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
then makes it an interrupted try (`interrupted:a_trial_could_not_be_read`), which runs again. With a traffic limit the
usage is unknown after such a stop, as after a kill. Files that stay unreadable keep the run stopped for good; that is
meant, because a rerun could replace a grade that is there. The task's test listing is read only where it decides: when
the result names a reward for an agent that took a turn. Missing beside a reward of 0, right after Harbor ended and
never seen by the Runner, it means `tests_did_not_start`; missing beside a reward of 1, missing later, unreadable, or
of another shape, it is not known. Harbor 0.30.0 writes `result.json` once, in place, at the very end of a trial; a
half-written one needs a hard kill within about a millisecond of that write. Stopping on it is right.

**Two losses that are not caught.** A grade on disk is protected against files that cannot be read, and against
anything that is gone although the Runner saw it or the server log proves it. Two losses read, in the files this lane
looks at, exactly like honest endings. They are not refused, because refusing them on those files alone would stop
every honest crash and every task whose test tools could not be installed:

1. `result.json` removed before the Runner ever saw it (it looks once a second while Harbor runs, and once more when
   Harbor ends) reads as Harbor ending without a result. The try is recorded as `no_result` and the task runs again.
2. `ctrf.json` removed beside a reward of 0 before the Runner ever saw it reads as `tests_did_not_start`. The task
   gets its one more try.

In both, a grade that was on disk is replaced by the outcome of the rerun. The files of every try are kept, so the
first result is still on disk beside the second, and each try's folder is made for its owner alone (mode 0700, as is
the output folder when the Runner makes it). With an attached server there is no server log, so "the server answered
this try" is not available as evidence either.

Who can cause them differs. The next two points are read from Harbor's source at tag v0.30.0, not observed in a
run.

- **Limit 2 is open to the task itself.** Harbor binds the trial's `verifier/`, `agent/` and artifacts folders
  read-write into the task's container for the whole trial and sets them to mode 0777, and its default verifier mode
  is shared: the tests run in the agent's own container. So a task's container can reach its own verifier folder. A
  process that the agent leaves running could delete `ctrf.json` beside a reward of 0 and earn the one more try that
  every ungraded task gets, never more. The same mount lets such a process write `reward.txt` and `ctrf.json`
  directly. That is Harbor's shared-verifier design and upstream of this lane: the lane reads what Harbor's verifier
  folder holds and cannot tell who wrote it.
- **Limit 1 is not open to the task's container.** `result.json` sits in the trial's folder, which is not mounted,
  and Harbor writes it once, after the environment has stopped. Only something else on this machine with access to
  the run's folder could remove it. Apart from the three mounted subfolders, nothing but Harbor and the Runner
  writes there.

Limit 1 is also not strictly beyond the files. Harbor's job-level `job/result.json` counts the trials it completed,
so "one completed trial, and no trial result" would show the loss. This second witness exists, the lane does not
read it yet, and using it is the planned follow-up.

The report carries the server log's own total (`summary.server_log_output_tokens`) beside the tries' total. After the
server has stopped, its whole log is read once more, and only once: that one count is charged, decides whether the
run is complete and within its token limit, and is the one shown. While the log cannot be read, the run cannot be
complete and nothing is changed. Every limit, the log included, is checked again after a task's image was fetched
and before Harbor starts, and only then does that try's token count begin. An interrupted try is
kept in `set_aside` with its time and server tokens, marked `interrupted`, and does not use up the task's
one more try.
`free_disk_gb` is checked for the output folder and for the disk with Docker's images.

Names are looked up through public DNS servers (1.1.1.1 and 8.8.8.8). Where a network
blocks those, tasks do not start.

## Outcomes

| Ending | Counts as |
|---|---|
| Tests ran after the agent finished or used all its turns | Passed or not passed |
| Tests ran after the agent ran out of time | Passed or not passed, shown as `out_of_time` |
| `tests_did_not_start`: the test tools could not be installed | `ungraded`. The benchmark itself writes 0 here. `tests_lost_to: package_lock` says that a package install was still running, most likely the agent's own |
| Anything else: container or Harbor failure | `ungraded`, so the run gets no score |

**A missed deadline stays visible.** Each try has `agent_out_of_time`, also if it got no grade, and the summary counts
the scheduled trials with such a try. Null means that another error hides it. The try's time and tokens stay too. On 21
December 2026 a model on a Mac ran `apt-get install` until its 900 seconds were over. The tests could not get the package
lock, none ran, and Harbor wrote 0. That is a missed deadline and no grade, not a failed task.

There is no score unless every scheduled task was graded. Nothing is retried within a
run. `--resume` runs an interrupted task again from scratch, and an ungraded one **once**.
An ungraded one gets no second try if its agent ran out of time or left the package lock held: the model had its turn.
A graded task is never repeated. Repeating until something passes would inflate the
score, so a task that stays ungraded leaves the run without one. The summary shows
`run_again` and `tries_used_up`, and `set_aside` lists the first tries. The files of
every try are kept under `private/`. The summary counts turns, unreadable replies and
reported tokens from both tries. Only the graded try can earn credit.

A new run needs an empty output folder, and nothing already in a folder is deleted.

**Time per task** is `time_per_task`: median, 95th percentile, longest and total time the
agent worked on a task. With fewer than 20 tasks the 95th percentile is the longest. Each
trial counts on its own. It covers waiting for replies, thinking, commands and repeated replies.
It leaves out setup (`setup_seconds`) and tests (`test_seconds`), which each trial lists. A
first try that had to be run again counts toward its task; a try that you, a limit
or a lost server interrupted does not (`interrupted_tries`). When that happens, the report
marks `time_per_task.partial` true and leaves `total_seconds` empty, even if a later try
earns a grade. Use the remaining times only to describe the recorded tries. A task without a time shows up
in `without_a_time`, and then there is no total. `passed_in_time` counts the passed tasks whose agent finished before
the task's time limit, which `time_multiplier` stretches.

`unreadable_replies` counts replies the agent could not parse. A high number points at
the model's output format more than at its skill.

Ctrl-C or a reached limit stops the run and removes its containers. After a kill or a
closed terminal they can stay behind until you run `--resume`.

## Limits of this version

- Harbor has no token limit per task. `total_output_tokens` covers the whole run, and a
  run that passes it gets no score, even in its last task. An attached server has no log
  to count from, so there the agent's own count is used, and only between tasks. That
  count is a minimum, so rely on `wall_seconds` there. If a try ends without any count,
  also because you stopped it, Runner was killed, or the container failed, the run ends
  as `output_tokens_unknown` and cannot go on.
- A run on an attached server can be resumed only if the server identifies its build,
  model and chat template, as llama-server does. vLLM and SGLang do not, so finish such
  a run in one go. A change that the server reports ends the run. A model swapped under
  the same name without any sign of it cannot be noticed, so do not touch the server.
- `output_tokens` is the agent's own count, which leaves out replies cut off at the
  length limit. `server_output_tokens` comes from the server's log and is the better
  number. It leaves out a reply that was cut short. A server that Runner started handles one
  at a time, so every try that did not finish normally (a timeout, a stop, a kill, a failed
  container) is charged one reply of the maximum length (`unlogged_tokens_at_most`), which
  counts toward `total_output_tokens`. The client timeout for one reply is at least two hours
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
