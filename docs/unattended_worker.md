# A worker that runs unattended

For a night in which the [experimental worker](experimental_worker.md) works through a queue and nobody is there. Two
things end such a night: the computer goes to sleep, or the worker crashes.

## What keeps the computer awake

The worker keeps the computer from going to sleep because nobody uses it. The screen still goes dark. When it does so is one option,
and the worker says at its start which one is on:

| Option | The computer is kept awake | For |
|---|---|---|
| `--keep-awake job` | while a job runs, and not between jobs | a computer that should sleep whenever it can |
| `--keep-awake queue`, the default | while a job runs, and for up to 30 minutes after a job or the start while the worker waits for the next one | a queue on a computer that you also use |
| `--keep-awake always` | as long as the worker runs | a machine that is given over to the queue |
| `--no-keep-awake` | never | |

**Why 30 minutes.** The worker asks for the next job at once after a finished one, 15 seconds after a failed one, and every minute where the
machine is busy. So 30 minutes are at least 30 looks, and as long as an index run itself waits for a busy machine. They also
cover a Hub that is away for a short time. The count begins again with each job, and not with each look. So a worker with nothing to do lets go
once and stays that way. A Hub that is away for longer, or a job queued in the middle of the night, needs `always`. So
does a `--poll-seconds` of more than 30 minutes.

`infergrade capability-index run`, started by hand, keeps the computer awake until it ends. It has no queue, so its only option is
`--no-keep-awake`.

| System | How | Tied to the Runner by |
|---|---|---|
| macOS | `caffeinate -i -w <process id>`, which is part of macOS | `caffeinate` itself, which ends when that process has ended |
| Linux with systemd | `systemd-inhibit --what=idle`, around a `tail` that waits for the process id | `tail`, which ends when that process has ended |
| Other Linux | Nothing. The worker says so | |
| Windows | `SetThreadExecutionState`, a call of the system | Windows, which drops the request with the thread that made it |

So it cannot outlive the Runner, also where the Runner is killed and can clean nothing up.

**What still puts the computer to sleep:**

- a closed lid, on battery and usually also on mains power
- Sleep in the menu, or a schedule that a person set
- an empty battery
- on Linux, a desktop that does not ask systemd before it goes to sleep

A sleeping computer hears of no new job.

## What sleep does to a job

The programs stand still: the model server, the benchmark, and the worker's word to the Hub every 15 seconds. After 120
seconds without that word the Hub counts the claim as lapsed. Only the same machine can take such a job again, so nobody else gets
it. When the computer wakes up, the worker's next word renews the claim and the run goes on. If you cancelled the job
in the meantime, the run stops then. A connection that did not survive the sleep is a failed request, as at any other time.

The questions of a benchmark do not suffer from it, except in agent tasks: a task whose time ran on during the
sleep is not graded. A timed run measures time, so do not trust one that the computer slept through.

This is from the code of the Runner and the Hub. No computer was put to sleep in the middle of a job to see it.

## After a crash

Unless the system does it, nothing starts the worker again. What it had is safe: the claim is in the state folder, and so is every
finished reply. Started again with the same `--state` folder it takes up the same job where it stopped.

**What goes on from where.** Finished benchmarks and saved replies are kept. A question whose reply was being written is asked again from its
beginning. Programs of LiveCodeBench whose test was cut short are all tested again, from the saved replies. A result that was
finished and not yet sent is sent.

**What the report says.** That the run ended abruptly, how often, when the last sign of it was and how long it stood still, under "Read
before using a score". A benchmark that broke off while it was asked says so in its own remarks. The time in between is in no time or speed.

**Do not update Runner in between.** A benchmark that broke off is continued only by the same version of the benchmark lane. After an update it is refused, and the
result has no score for it. Finished benchmarks are not affected.

**A power cut or a reset** also loses what was only in the computer's memory, which a killed process does not. The run's records and the model
server's log are put on the disk every two seconds. A damaged part of a model file is fetched again.

Two files in `scripts/unattended` let macOS or Linux start it again. They start the worker at login, and
again two minutes after a crash. Both use `--keep-awake always`, because a machine that is set up like this is given over to the queue. To
change that, write `queue` or `job` in its place before you install the file. Both also use `--for-service`, which changes how the worker ends:

| It ended because | Usually | With `--for-service` | Then |
|---|---|---|---|
| of a fault that nobody foresaw, or it was killed | 1, or the signal | the same | it starts again |
| of a full disk | 2 | 1 | it starts again |
| the machine is [on hold](experimental_worker.md#when-a-program-may-still-be-running) | 2, or 4 | 0 | it stays down until a person has looked |
| it crashed five times within two hours | | 0 | it stays down |
| the Hub refuses it, the feature is off, or it is not paired | 2, or 1 | 0 | it stays down |
| you stopped it | 130 | 0 | it stays down until the next login |

While the folder of `--files` is not there, a worker with `--for-service` waits and takes no job, for example until a drive is
mounted. Otherwise every job in the queue would fail for want of its model.

### How often

launchd has no limit on how often it starts something again, so the worker counts its crashes itself, on both systems alike.
It leaves a mark in the state folder when it starts and takes it away when it ends in order. A mark that is still there at the next start
was a crash: a fault, `kill -9`, a full disk, but also a power cut.

- **Five crashes within two hours:** the next start takes no job, says why and ends with 0, so it stays down. Look at the log. Two hours
  after the crashes it can be started again. To do it at once, forget them first:

  ```bash
  infergrade experimental-worker --clear-crashes --state ~/.infergrade/experimental-jobs
  ```

- **Two crashes at the same place of a job:** if the job saved nothing new between two crashes, it is not started a third time. It fails
  in the Hub with "this job ended its worker abruptly twice without getting any further in between, so it is not started a third time", and
  the worker goes on with the next one. A job that got further goes on after each crash, for example after two power cuts in
  one night, up to five crashes in all. A result that was already finished is sent all the same. A failed job begins from the start
  when you queue it anew.

The counts are in `crashes.json`, in the state folder and in the folder of each job. They hold times, and how much a job had saved. If the disk
is too full for them, the worker takes no job and is started again every two minutes until there is room.

### The hold comes first

A crash can leave a program running that a model wrote, and then nobody was there to look for it. Without more, the next
start would remove the folder that such a program is found by. So with `--for-service`, before the worker counts
anything or asks for a job, it looks into each job that crashed:

- If the crash came while such programs were tested, it asks macOS whether one of them still runs. If so, or if nobody can tell,
  the machine is on hold, with the PIDs, as after an orderly stop. It ends no program itself.
- If the index run had noted such a program and the worker crashed before the hold was written, the hold is written now.
- If nothing is left, the job goes on, or fails if it was the second crash.

A hold comes before both limits: the worker says that the machine is on hold, and the Hub hears that reason for the job. Neither
the two hours nor `--clear-crashes` ends a hold. Only `--clear-hold` does. On Linux the sandbox and the container end such programs
themselves, so there is nothing to ask.

### macOS

Pair the machine first, and stop a worker that already runs. In a checkout of this repository, with your own folder in the second line:

```bash
RUNNER="$(command -v infergrade)"
FILES=/Volumes/E/infergrade/files
mkdir -p "$FILES" "$HOME/Library/LaunchAgents"
sed -e "s|RUNNER|$RUNNER|" -e "s|FILES|$FILES|" -e "s|HOME|$HOME|" \
  scripts/unattended/com.infergrade.experimental-worker.plist \
  > "$HOME/Library/LaunchAgents/com.infergrade.experimental-worker.plist"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.infergrade.experimental-worker.plist"
tail -f "$HOME/Library/Logs/infergrade-worker.log"
```

The first job may make macOS ask whether the Runner may use an external drive. Be there for it. macOS asks the same about Desktop, Documents and
Downloads. If Runner itself is installed from a checkout in one of those, the worker stands still at its start, with nothing in the log,
until the question is answered.

```bash
launchctl kickstart "gui/$(id -u)/com.infergrade.experimental-worker"   # start it again after it stayed down
launchctl bootout "gui/$(id -u)/com.infergrade.experimental-worker"     # stop it; remove the file as well to end it for good
```

It runs only while you are logged in. After a restart, for example for an update of macOS, somebody has to log in.

### Linux

```bash
RUNNER="$(command -v infergrade)"
FILES="$HOME/infergrade-files"
mkdir -p "$FILES" "$HOME/.config/systemd/user"
sed -e "s|RUNNER|$RUNNER|" -e "s|FILES|$FILES|" scripts/unattended/infergrade-worker.service \
  > "$HOME/.config/systemd/user/infergrade-worker.service"
systemctl --user daemon-reload
systemctl --user enable --now infergrade-worker
loginctl enable-linger   # so that it runs while you are not logged in
journalctl --user -u infergrade-worker -f
```

After it stayed down, `systemctl --user start infergrade-worker` starts it again.

### What was tested

The files are read by the tests, and their command is one that the Runner takes. Neither was installed, and the Linux and Windows
ways to stay awake ran on no such computer. On a Mac, `caffeinate -i -w` was seen to end when its process was killed,
and the look after a crash was seen to find a program in a pass's sandbox.

## In the desktop app: a design, not built

The app keeps its computer awake as above, because it starts the same worker. The prototype on the branch
`feat/desktop-index-worker` leaves a worker that crashed down until a person presses Try again. It should try a few times itself:

- **When.** Only if the worker was ended by a signal or with 1, which no foreseen ending has. The prototype now has one state for every
  ending that it does not understand, so it has to keep the exit code.
- **How often.** After 1, 5 and 15 minutes. After the third try it stops, says "The worker stopped 4 times. It is not started again
  by itself", and shows Try again. The count begins again when a worker has run for an hour.
- **The job.** The app should start the worker with `--for-service`. Then the look for left programs, and the job that is failed after
  two crashes, are the same as above. The worker's own five crashes stay a second limit. With that option some endings are 0 in place of 2 or 4, so
  the app has to read the reason from the worker's last line, as it does now.
- **Never** while a hold stands, which is looked at again right before each try, or when the Hub said that the
  feature is off or refused the pairing. Also never when the person switched it off, or another worker has the folder.
- **What the person sees.** "The worker stopped. Next try in 5 minutes", with Try again beside it.
- **Where.** In `Keeper` of `index_worker.rs`: `ended()` notes the time of the next try, and `look()`, which runs every 10
  seconds, starts it. The clock is passed in, so that a test needs no waiting.

It is not in this branch because `Keeper` is not on `main`. The app should not use the launch agent as well: the second worker
finds the state folder in use and ends.
