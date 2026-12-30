# How code written by a model is run

Some benchmarks test programs that the model wrote. Runner never runs such a program directly on your machine as an
ordinary process.

| Benchmark | Where its programs run |
|---|---|
| LiveCodeBench | One sandbox for each problem: macOS's own, Linux's own, or a container |
| SciCode | A container built by `prepare`, without network. Docker is needed |
| Terminal-Bench | The task's own container. **It has Internet access**, see [below](#terminal-bench) |
| EvalPlus and repository edit | A container |

IFEval, tool-use and other benchmarks execute nothing that a model wrote: tool arguments are read as data.

A LiveCodeBench request must say `"model_code": "runs_in_a_sandbox"`. There is no value that allows less, and no
environment variable that switches the sandbox off. If no sandbox works on a machine, the benchmark is refused.

## The three sandboxes

| | macOS (`sandbox-exec`) | Linux (namespaces, Landlock, seccomp) | Container |
|---|---|---|---|
| Network | None, except one port on this machine where Runner repeats the saved reply | Only its own loopback | Only its own loopback |
| Can write | One folder, removed afterwards | The same, and a private `/tmp` | The same, and a private `/tmp` |
| Can read | System folders, the test tools, its own problem | The same | What is in the container, and its own problem |
| Your home folder | Cannot be opened or listed. That a file exists, its size and dates can be asked | Not visible | Not there |
| Other programs | Cannot be signalled | Cannot be seen or signalled | Not there |
| Limits | None on memory or processes | 512 processes, 1 GB of temporary files | 4 GB of memory, 2 processors, 512 processes, 1 GB of temporary files |
| Left running afterwards | Runner looks for it and ends it, [see below](#what-a-program-leaves-running-on-macos) | Nothing | Nothing |

Runner tries the sandbox before the first LiveCodeBench question and refuses that benchmark if it does not hold: it
starts a process the way the benchmark's test runner does, and saves settings exactly as the benchmark tool does. A run
of several benchmarks, such as the capability index, makes the trial when it comes to LiveCodeBench, so the benchmarks
before it have been asked by then; they keep their scores. The report names the sandbox that was used
(`identity.harness.sandbox.kind`). `INFERGRADE_LIVECODEBENCH_SANDBOX=docker` chooses the container where another would
be used.

**Which Linux systems.** Linux's own sandbox needs unprivileged user namespaces and Landlock (Linux 5.13 or later), as
on Ubuntu 22.04 as shipped. Ubuntu 23.10 and later refuse it as shipped, and so does the inside of an ordinary
container. There, `infergrade public-benchmark prepare --harness evalscope --livecodebench` builds the container. Runner
never changes a system setting to get around that and does not ask you to.

**Which kernel gives what.** The kernel says which version of Landlock it has, and Runner goes by that number.

| Kernel | Landlock | Moving a file into another folder, inside the folder that can be written |
|---|---|---|
| Linux 5.13 to 5.18, such as Ubuntu 22.04's own 5.15 | Version 1 | The kernel refuses it for every sandboxed process (`EXDEV`, as for a move to another disk). Runner copies one file for the benchmark tool, see below |
| Linux 5.19 and later | Version 2 or later | The kernel does it |

The benchmark tool saves its settings before each problem: it writes `task_config.yaml` in a temporary folder inside
its `configs` folder and moves the file into `configs`. With Landlock version 1 that fails, so there Runner starts the
tool by a few lines of its own that copy this one file when the kernel has answered `EXDEV`: only the file of that
name, from such a temporary folder, into the `configs` folder of the problem being graded. The copy is made under
another name in `configs` and moved onto the settings there, so they are there whole or not at all, and if it fails the
settings that were there and the new ones stay as they were. Every other move that the kernel refuses stays refused,
with the kernel's own error. No file of the tool is changed and no rule of the sandbox: what can be read, written and
reached is the same. The processes in which the programs are tested are started afresh by the tool and do not have
these lines. Each copy is written to the run's `private/grading.log`. The report says so beside the kind of sandbox,
`"moves_between_folders": "copied_where_the_kernel_refuses"`, and every attempt of a run in Linux's own sandbox records
the Landlock version (`attempts[].sandbox`). The trial checks the limits each time: that another move is still
refused, and that a copy which fails halfway harms neither file.

That the kernel refuses such a move with version 1 is in its documentation (landlock(7), `LANDLOCK_ACCESS_FS_REFER`),
which also gives the kernel versions above. The copying was tested on a newer kernel whose sandbox was held to the
rights of version 1, which that kernel answers the same way. It has not yet been tested on a kernel from 5.13 to 5.18
itself.

## What a sandbox does not do

- **A program can pass its own problem without solving it.** The benchmark's test runner holds the expected outputs in
  the same process as the program. No sandbox changes that. It cannot reach other problems, their tests or their
  grades. Every report says so in `grade_integrity`.
- **The kernel is the wall.** Keep the system and Docker up to date.
- **It can use up the machine.** Processor time is not limited, and on macOS and Linux neither is memory. Runner ends a
  sandbox whose folder passes 4 GB or 200,000 files, and looks every two seconds, so a fast program can write more.
- **Apple calls `sandbox-exec` deprecated.** It still ships with macOS 27.
- **Nobody independent has checked the arrangement.**

If Runner is killed while it tests programs, a container can stay behind. The next start or `rescore` removes it.

## What a program leaves running on macOS

A program can start a process that outlives its sandbox. Runner finds it by the sandbox's rules, ends it by its
process id and the kernel's version of that id, and looks again. That problem gets no grade, and the others go on.

If Runner cannot be sure that everything ended, it stops, names the process ids and ends with status 3. Check and end
those processes, then give the same command again. If Runner itself was killed with `kill -9`, nothing looks for what a
program left.

## Terminal-Bench

The model works in the task's own container. It gets no folder, credentials or Docker socket of yours, and a guard
refuses private and local addresses. Three gaps remain:

- **The Internet stays open,** because the tasks install their test tools from there. A model could look things up.
- A port that your router forwards to this machine can be reached like from outside.
- In Terminal-Bench 4.1 the tests run in a second container outside the guard.

Use a machine that holds nothing sensitive.

## Use the Linux sandbox in your own code

`infergrade.confine_linux` uses only the kernel and Python's standard library: no Docker, no root.

```python
from infergrade import confine_linux

works, why = confine_linux.available()
if works:
    prefix = confine_linux.command_prefix(write=[scratch], read=[tools, their_python], max_processes=256, max_memory_mb=4096)
    process = subprocess.Popen(prefix + ["python3", "grade.py"], cwd=scratch, env=clean_environment, start_new_session=True)
```

Give it every folder that the command needs, a clean environment and a time limit of your own, and treat the files that
come out as untrusted. `python3 -I confine_linux.py --status` prints what the machine offers. The module's
documentation describes a second, reduced level and what each level refuses.

Where `--status` says `"landlock_abi": 1` (Linux 5.13 to 5.18), a confined command cannot move or link a file into
another folder, also not between two folders that it may write in. A command that does so has to copy there.
