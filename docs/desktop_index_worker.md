# Capability index runs in the desktop app

A prototype, off by default. It lets the desktop app take the capability index runs that somebody queues for this machine in
the Hub, so that nobody has to pair the command line and keep `infergrade experimental-worker` open in a terminal.
The worker itself is described in [the experimental worker](experimental_worker.md).

## What was there before

The app could already start an experimental worker (`experiments.rs`), and nothing in its window did. That worker takes jobs for
setups that were written on this machine, with `--only-ready --setups`. It is not started with `--capability-index`, so it
offers no job that names its own model, which is what the Hub queues for an index run. It also starts only by a press, and
the app cannot quit while it runs.

## What it does

Settings, under This machine, has **Take capability index runs from your Hub**, with the folder for models and servers.

- **On**, the app keeps one worker running while it is open: `experimental-worker --capability-index --files <folder> --state
  <settings folder>/index-worker/<runner id> --api-url <the paired Hub>`. It starts again when the app is opened.
- **The identity is the app's own.** Token, Hub and runner id come from the one credential record, read under the pairing
  lock. The token goes to the worker in `INFERGRADE_HUB_TOKEN`, and is in no argument and no file. Each runner id has a state
  folder of its own, so a new pairing never continues what an earlier one claimed.
- **It stops in order**, with the signal that Ctrl-C sends, and a run goes back to the queue: when the switch goes off, when
  another folder is chosen, before the machine is disconnected or paired with a code, before an update restarts the app, and when the
  app quits. Quitting waits for it, for up to 90 seconds. If it does not end, the app stays open and says so, and a pairing is not changed.
- **A missing drive is said as one.** With the folder, the app saves which drive it was on. If the drive is away, or only an
  empty folder of its name is left, nothing starts and nothing is created there. A worker that runs is stopped after two looks,
  10 seconds apart, and starts again when the drive is back.
- **The window shows words of its own**, never the text of a process: that it waits, the job's tier, batch and model name, which
  benchmark of how many, how many questions are answered, and how the last run ended. It reads the lines that the worker prints
  anyway. There is no second channel, and the Hub is not asked.
- **Not switched on.** A Hub without the feature answers a claim with 404, and one that has it off for this account with 403. The worker
  ends, the window says "not switched on for your account", and the app does not ask again until a person presses Try again,
  the machine is paired again or the app is opened again.
- **A hold stays until a person ends it.** It means that a program that a model wrote may still be running here. The window, and
  Home too, names the processes. **I checked. Clear the hold…** asks once more and then runs `experimental-worker --clear-hold`.
  The app refuses if the hold is not the one that the person was shown. It never ends one by itself, and switching off does not end it.

The screen, in words:

```text
Take capability index runs from your Hub                                   [ on ]
While Runner is open, it runs the models that you queue in your Hub, one after another. …
/Volumes/E/infergrade                                            [ Change folder ]
812 GiB free
Running: spark-x2.6-4b · quick tier · batch 2
GPQA Diamond, 2 of 4 · 31 of 50 questions answered
```

## What it deliberately does not do

- **No restart after an ending that it does not understand.** It says so and waits for a person. A worker that crashes at night stays down.
- **No change to the sandbox, the queue or the run.** Those are the worker's.
- **No second run beside another benchmark.** The worker waits for the app's listener and the listener for it, by the lock they
  share. A private benchmark and clearing the model cache need the switch off, as they need listening to be stopped.
- **No Windows**, and no Mac with an Intel processor: the index run itself does not work there.
- **It does not keep the computer awake**, and does not open the app at login. Open at login and Keep running in background are
  switches of their own.
- **It does not see a hold that another worker left** until its own worker is started and says so.
- **A Hub that has other experimental jobs on and only the index off** gives no sign: the worker then waits.

## What to check by hand in the real app

Nothing here was tried in the running app. Before it could ship, on a Mac with the signed build:

1. The switch asks for a folder with the system's own dialog. macOS asks once for access to an external drive, and the worker
   that the app starts can read and write there. With the access refused, the window must not say that the drive is missing.
2. A run queued in the Hub starts, shows its progress, and the report arrives. The Hub shows it for the app's machine, not the command line's.
3. Quit from the menu bar, the Dock and with Cmd-Q while it waits and while a run is going: the app ends, and Activity
   Monitor shows no `llama-server` and no Python of Runner's afterwards. Open it again: the same run goes on.
4. Log out and shut the computer down during a run. The system may not wait 90 seconds.
5. Disconnect, and connect to another account, while a run is going.
6. Pull the external drive while it waits and during a run, and plug it in again. Let the computer sleep with the drive attached.
7. A real hold, or a made-up `cleanup-hold.json` in the state folder: the words on Home and in Settings, the question, and that Cancel leaves it.
8. An account without the feature: the sentence, and in the Hub's log one refused claim and not a stream of them.
9. Install an update during a run. It must ask first, and no worker may live on without the app.
10. The credential store asks for nothing new when the app opens with the switch on.
11. The row in light and dark, in a narrow window, with VoiceOver, and with a very long folder name.
