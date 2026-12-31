# The desktop app

InferGrade Runner for macOS, Windows and Linux. On a Mac, keep one copy, in `/Applications`: two copies share the
same pairing, and the system may open the wrong one.

## Connect to the Hub

**Home → Connect**, or **Settings → Connect in browser**, shows a short code and opens the Hub, where you approve the
machine. A pasted pairing code works too. The machine's token is kept in the system's credential store.

- **Machine name:** Settings shows the name that the Hub uses and lets you change it, up to 120 characters.
- **Disconnect** removes the pairing from this machine.

## Run queued benchmarks

While Runner listens, it takes the runs that you queue for this machine.

- **Pause new jobs** lets the current run finish and takes no other. **Stop listening** interrupts it.
- **Activity** lists the last 100 Hub jobs of this machine: Now, Up next, Needs attention and Finished.
- **View results** on a finished job shows the accepted results and opens them in the Hub: in the comparison where the
  result can be drawn there, and otherwise as a report.
- **Finish notifications** are off until you switch them on. They never name a model, a score or a job.

## Capability index runs

Experimental. While Runner listens, it also takes the [capability index](capability-index.md) runs that you queue for this machine, one job at a
time beside ordinary benchmarks. That needs a Mac with Apple silicon, or Linux on x86-64. Elsewhere Settings says so and nothing else changes.

- **Results go to your Hub**, where index results are [public once the public index is open](capability-index.md#send-a-run-to-the-hub).
- **Models are kept.** Runner downloads each model, 1 to 37 GB for the ones that it lists, and does not delete it. They go to
  `~/.cache/infergrade/capability-index`. **Settings → Change folder** names another place, from the next **Start listening** on, and moves
  nothing. The benchmark tools take about 1.2 GB more, in Runner's own cache.
- **Programs that a model writes** are run on this machine to test them, only [in a sandbox](sandbox.md).
- **Pause new jobs** holds these runs too. **Stop listening** gives a run back to the queue, and it continues later. That can take a minute and a half.
- If the drive with the folder that you chose is not connected, no index run is taken and ordinary benchmarks go on. If it goes while an index run is
  downloading, that run goes back to the queue, and nothing is written in the folder's place.
- **On hold** means that a program which a model wrote may still be running. Runner names the processes and takes no job from your Hub until you have
  checked them and choose **I checked. End the hold**. That ends only what was named: if anything was added since, Runner shows the hold again. It is shown also
  while the drive with your models is away.
- The Linux AppImage needs a Python 3.11 to 3.13 on the system for the benchmark tools. Without one, Settings says so and ordinary benchmarks go on.

## Run in the background

Both options are in Settings and off by default.

- **Keep running in background:** closing the window hides it, and the tray icon brings it back. On Linux this needs a desktop with a tray.
- **Open at login** opens the app. It does not start a benchmark by itself. If you move the app, remove the old login
  entry in the system's settings first.

While Runner listens or works, Quit is refused, and so is closing the window unless that only hides it. Quit from the macOS Dock, logging out and
shutting down cannot be refused. The app then starts nothing more, asks its work to stop and waits up to 20 seconds. That is a best effort: a listener
that needs longer has been asked and gives its run back by itself, if the computer stays on. A listener whose app is gone, also after a crash, takes
no more jobs. A run that was not given back goes on when Runner listens again. On Windows the work is ended by force.

## Models

- **Found models:** the app looks in the usual folders of LM Studio, Hugging Face and Ollama. You can add up to 16
  folders. *Stop scanning* forgets a folder and leaves its files alone. The list is not
  sent to the Hub, but the results of a Hub run [can contain folder paths](hub-jobs.md#what-is-sent).
- A listed file has a GGUF header. Whether it loads and fits is only known when it runs.
- **Private benchmark:** scores a local file without pairing, download or upload. See
  [what it asks](first-run.md#3-run).

## Disk space

Models that Runner downloaded show their size. You can keep or delete each one, or clear all that are not marked
*Keep* with **Clear unkept downloads**. Files from other programs and partial downloads are never touched. You can set a limit of 25, 50, 100 or
200 GiB. Lowering it asks before the oldest downloads are removed. Nothing is deleted automatically.

## Hugging Face access

For gated or private models, save a personal access token in Settings. It is kept in the system's credential store,
used for Hugging Face, and not sent to the Hub. A token in the environment takes precedence. You
still have to accept a gated model's licence on its page. A change takes effect when the listener starts again.

## llama.cpp and GPUs

The app installs a pinned llama.cpp build when you ask it to and never switches it silently. See
[the managed runtime](runtimes.md). With several NVIDIA cards, Settings lets you choose which ones to
use. See [choosing cards](runtimes.md#choose-nvidia-cards).

## Updates

Use **Check for updates**, **Install update** and **Relaunch**. On Linux this works for the AppImage in a folder that
you can write to; a `.deb` is updated with your package manager. App updates and llama.cpp updates are separate.

If macOS says that the app "is damaged and can't be opened", delete it and download it again from the release page. Do
not work around Gatekeeper. When something else fails, see [troubleshooting](troubleshooting.md).
