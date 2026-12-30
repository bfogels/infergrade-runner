# Install

| Machine | Use |
|---|---|
| Mac with Apple Silicon | [The desktop app](#the-desktop-app) |
| Windows or Linux with a screen | [The desktop app](#the-desktop-app) |
| Linux server | [The headless install](#a-linux-server) |
| Any, for development | [A source checkout](#a-source-checkout) |

[Runtimes and GPUs](runtimes.md) says which machines and cards are supported.

## The desktop app

Download it from [the latest release](https://github.com/bfogels/infergrade-runner/releases/latest).

- **macOS:** open the DMG and move the app to `/Applications`. Keep one copy only.
- **Linux:** an AppImage or a `.deb` for x86_64.
- **Windows:** the MSI or the EXE installer. Windows is a preview.

The app brings its own Python and installs a pinned llama.cpp when you ask it to. [Desktop app](desktop.md) explains the
rest.

## A Linux server

For x86_64 with Ubuntu 22.04 or later, or Debian 12 or later:

```bash
curl -fsSL https://github.com/bfogels/infergrade-runner/releases/latest/download/install.sh | bash
~/.local/bin/infergrade pair --start
```

The first command installs Runner for your user, with a Python of its own, missing distribution packages and the default
llama.cpp build. Runner and the capability index's benchmark tools run on that Python, so it does not matter which version
your distribution has. The installer itself uses the distribution's `python3` to check and unpack the download. It may ask for administrator access for the packages. It does not replace GPU drivers.
`INFERGRADE_INSTALL_DIR` and `INFERGRADE_BIN_DIR` choose other folders.

The second command shows a link. Open it, approve the machine, and Runner starts to [take jobs](hub-jobs.md). Leave it out
if you only want local runs.

**Later, `~/.local/bin/infergrade start` is all that a server needs.** It takes the benchmarks and the
[capability index runs](hub-jobs.md#capability-index-jobs) that you queue on the Hub, one at a time. Index runs download their models to
`~/.cache/infergrade/capability-index`; `--files <folder>` puts them on another disk. Their benchmark tools need Python 3.11 to 3.13 on the
system. Without one, `start` says so and takes the other benchmarks.

- A llama.cpp that you selected before is kept. It is verified and never upgraded silently.
- An install from before Runner brought its own Python gets it when you run the install command again.
- A failed setup keeps the previous version working.
- An NVIDIA machine without a usable card stops with the reason. It does not turn into a CPU run.

To try a package that you built yourself, `bash scripts/install_built_headless.sh <folder>` runs the package's own
`install.sh`, with all its checks, on what `scripts/package_headless_runner.py` wrote.

## A source checkout

You need Python 3.8 or later.

```bash
git clone https://github.com/bfogels/infergrade-runner.git
cd infergrade-runner
python3 -m pip install -e ./python/runner-core
infergrade --help
```

Without installing, use `PYTHONPATH=python/runner-core/src python3 -m infergrade` in place of `infergrade`.

Then get llama.cpp: `brew install llama.cpp` on a Mac, or `infergrade install-runtime --runtime llama.cpp --execute`,
which needs Runner's native program (`cargo build --release -p infergrade-runner-cli`) on the `PATH`.

The experimental benchmark tools need more, and say so when you prepare them: from a checkout Python 3.11 to 3.13, and for
some benchmarks Docker.

## Docker

Docker should not be required for the first local benchmark. On a Mac, do not run the model in a container: it cannot
reach the GPU through Metal there. Docker remains supported for advanced sandboxed benchmarks, such as those that execute
code, and for people who want the whole Runner in containers:

```bash
infergrade install-images
infergrade start --execution-mode local_container
```

## Update and remove

The desktop app updates itself under **Check for updates**, except a `.deb`, which your package manager updates. On a
server, run the install command again. Updates of the app and of llama.cpp are separate.

`infergrade unpair` removes the saved pairing. Downloaded models and runtimes are in `~/.cache/infergrade`.
