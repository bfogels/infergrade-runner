# A worker that runs unattended

For a night in which the [experimental worker](experimental_worker.md) works through a queue and nobody is there. Two
things end such a night: the computer goes to sleep, or the worker crashes.

## What keeps the computer awake

While a job runs, the worker keeps the computer from going to sleep because nobody uses it, and lets go when the job has
ended, however it ended. `infergrade capability-index run` does the same for as long as it runs. The screen still goes
dark. Both say so when they start. `--no-keep-awake` turns it off.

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

**Between two jobs nothing holds it.** After a finished job the worker asks for the next one at once, and after a failed one
15 seconds later. A computer that is set to sleep soon could go to sleep in that gap, and also while the worker waits: for a job, for
the Hub, or for a busy machine. A sleeping computer hears of no new job. For a whole night, also set the
computer itself not to sleep.

## What sleep does to a job

The programs stand still: the model server, the benchmark, and the worker's word to the Hub every 15 seconds. After 120
seconds without that word the Hub counts the claim as lapsed. Only the same machine can take such a job again, so nobody else gets
it. When the computer wakes up, the worker's next word renews the claim and the run goes on. If you cancelled the job
in the meantime, the run stops then. A connection that did not survive the sleep is a failed request, as at any other time.

The questions of a benchmark do not suffer from it, except in agent tasks: a task whose time ran on during the
sleep is not graded. A timed run measures time, so do not trust one that the computer slept through.

This is from the code of the Runner and the Hub. No computer was put to sleep in the middle of a job to see it.

## After a crash

Nothing in the Runner starts the worker again. What it had is safe: the claim is in the state folder, and so is every
finished reply. Started again with the same `--state` folder it takes up the same job where it stopped.

macOS and Linux can start it again by themselves. Two files in `scripts/unattended` tell them how. They start the worker at login, and
again two minutes after a crash. Both use `--for-service`, which changes how the worker ends:

| It ended because | Usually | With `--for-service` | Then |
|---|---|---|---|
| of a fault that nobody foresaw, or it was killed | 1, or the signal | the same | it starts again |
| of a full disk, or a drive that is not there | 2 | 1 | it starts again |
| the machine is [on hold](experimental_worker.md#when-a-program-may-still-be-running) | 2, or 4 | 0 | it stays down until a person has looked |
| the Hub refuses it, the feature is off, or it is not paired | 2, or 1 | 0 | it stays down |
| you stopped it | 130 | 0 | it stays down until the next login |

Nothing here ends a hold. After a login on a machine that is on hold the worker starts, says why it takes no job, and ends.

With `--for-service` the folder of `--files` must be there before the worker takes a job. If a drive is not mounted yet, the worker
ends and is started again until it is. Otherwise every job in the queue would fail for want of its model.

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

The first job may make macOS ask whether the Runner may use an external drive. Be there for it.

```bash
launchctl kickstart "gui/$(id -u)/com.infergrade.experimental-worker"   # start it again after it stayed down
launchctl bootout "gui/$(id -u)/com.infergrade.experimental-worker"     # stop it; remove the file as well to end it for good
```

It runs only while you are logged in. After a restart, for example for an update of macOS, somebody has to log in. launchd has
no limit on how often it starts a worker again: one that crashes every time does so every two minutes until somebody looks.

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

After five starts within two hours it stays down. `systemctl --user reset-failed infergrade-worker` and then
`systemctl --user start infergrade-worker` start it again.

### What was tested

The files are read by the tests, and their command is one that the Runner takes. Neither was installed, and the Linux and Windows
ways to stay awake ran on no such computer. On a Mac, `caffeinate -i -w` was seen to end when its process was killed.

## In the desktop app: a design, not built

The app keeps its computer awake as above, because it starts the same worker. The prototype on the branch
`feat/desktop-index-worker` leaves a worker that crashed down until a person presses Try again. It should try a few times itself:

- **When.** Only if the worker was ended by a signal or with 1, which no foreseen ending has. The prototype now has one state for every
  ending that it does not understand, so it has to keep the exit code.
- **How often.** After 1, 5 and 15 minutes. After the third try it stops, says "The worker stopped 4 times. It is not started again
  by itself", and shows Try again. The count begins again when a worker has run for an hour.
- **Never** while a hold stands, which is looked at again right before each try, or when the Hub said that the
  feature is off or refused the pairing. Also never when the person switched it off, or another worker has the folder.
- **What the person sees.** "The worker stopped. Next try in 5 minutes", with Try again beside it.
- **Where.** In `Keeper` of `index_worker.rs`: `ended()` notes the time of the next try, and `look()`, which runs every 10
  seconds, starts it. The clock is passed in, so that a test needs no waiting.

It is not in this branch because `Keeper` is not on `main`. The app should not use the launch agent as well: the second worker
finds the state folder in use and ends.
