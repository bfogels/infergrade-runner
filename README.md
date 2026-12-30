# InferGrade Runner

[![Latest release](https://img.shields.io/github/v/release/bfogels/infergrade-runner)](https://github.com/bfogels/infergrade-runner/releases/latest)
[![License](https://img.shields.io/github/license/bfogels/infergrade-runner)](LICENSE)

InferGrade Runner benchmarks language models on your own computer. It runs a model file with
[llama.cpp](https://github.com/ggml-org/llama.cpp), measures how fast it answers and how well it does on a set of tasks,
and writes a report. It is for people who run models locally and want to know which model, at which compression level
(quantization), suits their hardware.

A finished run is a folder with JSON results and a `report.md`. An excerpt:

```text
- Execution mode: local_native
- Accelerator: Apple M1 Pro

| Profile | TTFT p50 | Decode tok/s | Load time | Peak VRAM | Failure rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| interactive_chat_v1 | 204 ms | 69.63 | 1994 ms | 6359 MB | 0.0% |
```

This one was written in Runner's simulation mode: the layout is real, the measurements are not. TTFT is the time to the
first token.

> **Preview software.** Apple Silicon Macs are the main path. See [what works today](#what-works-today).

## Install

**Desktop app.** It brings its own Python and can install llama.cpp for you.

| System | Download |
| --- | --- |
| macOS, Apple Silicon | [.dmg](https://github.com/bfogels/infergrade-runner/releases/latest/download/InferGrade.Runner.macOS-arm64.dmg) |
| Windows x64 | [.exe](https://github.com/bfogels/infergrade-runner/releases/latest/download/InferGrade.Runner.Windows-x64.exe) or [.msi](https://github.com/bfogels/infergrade-runner/releases/latest/download/InferGrade.Runner.Windows-x64.msi) |
| Linux x86_64 | [.deb](https://github.com/bfogels/infergrade-runner/releases/latest/download/InferGrade.Runner.Linux-x86_64.deb) or [.AppImage](https://github.com/bfogels/infergrade-runner/releases/latest/download/InferGrade.Runner.Linux-x86_64.AppImage) |

**Linux server, no desktop** (Ubuntu 22.04+ or Debian 12+, x86_64):

```bash
curl -fsSL https://github.com/bfogels/infergrade-runner/releases/latest/download/install.sh | bash
```

This installs Runner and llama.cpp for your user. It may ask for administrator rights to add missing system packages.

**The `infergrade` command** used below comes with the server install, as `~/.local/bin/infergrade` (add that folder to your
`PATH` if it is not there), or from [source](#run-from-source). The desktop app does not install it.

## Run your first benchmark

**On your own, without an account.** In the app, open **Models**, then **Check a model offline**. Choose a GGUF file (the
model format llama.cpp reads) and a use case, and start the private benchmark. From a terminal:

```bash
infergrade benchmark-local --use-case reasoning \
  --model-file /path/to/model.gguf \
  --llama-cpp-cli-path /path/to/llama-cli \
  --llama-cpp-server-path /path/to/llama-server
```

`infergrade doctor --json` shows where `llama-cli` and `llama-server` are.

**With the Hub.** InferGrade Hub (`infergrade.com`) is the hosted service where you choose a model and a task, queue runs
for your machines and compare results. In the app, choose **Connect in browser** on Home and approve the machine. From a
terminal:

```bash
infergrade pair --start
```

This gives you a link and a code. Once you approve the machine, Runner waits for jobs from the Hub, runs them and sends
the results back.

**How long it takes.** Runner's own estimates are 1 to 5 minutes for the chat speed check and 15 to 90 minutes for IFEval,
an instruction-following benchmark. Downloading a model comes on top.

**Where results go.** From a terminal, Hub runs are kept in `~/.cache/infergrade/runs/` and private ones in
`~/.config/infergrade/private-runs/`. In the app, see **Activity**.

## What works today

| Machine | Status |
| --- | --- |
| Mac, Apple Silicon | The main path. Runs on the GPU through Metal. The app is signed and notarized. |
| Linux x86_64 | Technical beta. Release checks install and start it. The llama.cpp build for NVIDIA, AMD or CPU is chosen for you. |
| Windows x64 | Technical beta. The app is signed, and release checks install and start it. |
| Intel Mac, Linux on ARM | No app or installer. Source only, on the CPU. |

- **GPUs on Linux and Windows are less proven.** Release checks run on machines without a GPU. Experimental benchmarks
  have been measured on NVIDIA cards; a complete Hub run on Windows with NVIDIA has not been shown.
- **Docker is optional.** Your first local benchmark does not need it. Some Hub benchmarks do, for example MMLU-Pro,
  GPQA Diamond and the ones that run code written by a model.
- **The supported engine is llama.cpp with GGUF files.** Work with other engines is experimental.
- **The capability index is experimental.** It combines public benchmarks such as GPQA Diamond and LiveCodeBench into one
  number for a model file. The Standard tier asks 160 questions and gives an estimate. Complete asks 416 and covers tool use
  too. With an earlier candidate of the index, a whole run of Complete's questions and one uncounted benchmark took 6 hours and
  20 minutes for a 30B mixture-of-experts model on an RTX 5090. `infergrade capability-index describe` shows what it asks.

## What leaves your machine

- **Private benchmarks upload nothing.** They need no pairing and download no model.
- **A paired machine tells the Hub about itself:** its host name, its hardware and software, whether it is busy, and the
  results of its readiness checks, which include where llama.cpp is installed.
- **A Hub run sends progress while it runs, and then its result:** the model and its address as given, settings, hardware,
  timings, scores and per-question results, which for some benchmarks include the letter the model chose. A manifest,
  a validation record and, when there is one, a record of the llama.cpp build go with it.
- **A failed run sends its error message.** If a model does not load, that includes the last lines of the llama.cpp log.
- **Results and error messages can contain folder paths** from your machine, and those often contain your user name.
- **A capability index result sent to InferGrade is public there once its public index is open.** Until then only your
  account can see it. It cannot be deleted there, only retracted. A run by hand sends nothing unless you deliver it. A
  machine that listens with `infergrade start`, and the experimental worker, send each index run that they finish.
- **Not uploaded:** the model file and the separate files with the model's raw replies.
- **Downloads:** models come from wherever their address points, often Hugging Face; llama.cpp from GitHub; the images of
  Docker benchmarks from GitHub's registry. Opening **Advanced** in the app's Settings fetches a list of llama.cpp builds
  from InferGrade, and **Check for updates** asks GitHub.
- **A Hugging Face token saved in the app** is kept in your system's credential store, used for Hugging Face, and not sent
  to the Hub.

Give models by public addresses only, never by one that holds a password, a token or a signed link. Do not share a run that
used a private link.

**Disconnect** in the app's Settings removes the app's pairing from this machine, and `infergrade unpair` removes the command
line's. Neither tells the Hub.

## Run from source

You need Python 3.8 or newer (the tests run on 3.11) and llama.cpp. On an Apple Silicon Mac:

```bash
brew install llama.cpp
git clone https://github.com/bfogels/infergrade-runner.git
cd infergrade-runner
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -e ./python/runner-core
infergrade doctor
```

`doctor` checks the machine and runs no benchmark. `infergrade --help` lists the everyday commands, and
`infergrade --all --help` lists every command.

## Documentation

- [Install](docs/install.md): the desktop app, a Linux server, a source checkout
- [Runtimes and GPUs](docs/runtimes.md): systems, cards and llama.cpp builds
- [Benchmarks](docs/benchmarks.md): what can be asked, and how to choose
- [Capability index](docs/capability-index.md): one number for a model file
- [Runner and the Hub](docs/hub-jobs.md): pair a machine, take jobs, and what is sent
- [Troubleshooting](docs/troubleshooting.md): failed installs, pairings, runs and uploads
- [Third-party licenses](docs/contributing/third-party-licenses.md): code and data from others
- [Documentation index](docs/README.md): all guides and the reference
- [Architecture](ARCHITECTURE.md): how the parts fit together
- [Changelog](CHANGELOG.md): what changed in each release

## Contributing and help

Ask questions and report bugs in [issues](https://github.com/bfogels/infergrade-runner/issues), without tokens or private
files. Report security problems privately, as [SECURITY.md](SECURITY.md) describes.

Before a pull request, read [CONTRIBUTING.md](CONTRIBUTING.md) and run the Python tests with `./scripts/test_all.sh`.

## License

[Apache License 2.0](LICENSE). Benchmark material from others keeps its own license; see
[third_party](third_party/README.md).
