# InferGrade Runner

Which model file, at which quantization, should you run on **your** hardware for **your** task? Runner helps you find
out: it benchmarks local models on your own machine, in speed and in the quality of the answers, and writes a report
that says exactly what was measured.

It runs GGUF models with `llama.cpp` on macOS, Linux and Windows. You need no account for local runs. With the InferGrade
Hub you can also plan runs in the browser, let paired machines execute them, and compare the results.

## Status

Runner is preview software.

- **Works today:** the signed macOS app for Apple Silicon, the Linux packages and headless install, native `llama.cpp`
  runs, private local benchmarks, Hub pairing and upload.
- **Preview:** Windows. Windows with NVIDIA has not been proven end to end.
- **Experimental:** the capability index, the public benchmark lane and the speed tools. Their formats can change.

## Install

| Machine | How |
|---|---|
| Mac with Apple Silicon | [Download the app](https://github.com/bfogels/infergrade-runner/releases/latest) and move it to `/Applications` |
| Linux server | `curl -fsSL https://github.com/bfogels/infergrade-runner/releases/latest/download/install.sh \| bash` |
| From source | `python3 -m pip install -e ./python/runner-core` in a checkout |

[Install](docs/install.md) has the details for each system.

The desktop app has a native first-run lane for macOS Apple Silicon: a local GGUF model with a Runner-pinned managed fallback,
a reviewed build from signed runtime-catalog metadata, or your own `llama-cli`. The catalog's signature is InferGrade's
and does not represent an upstream artifact signature. Docker will not be required for the first local benchmark.
Docker remains supported for advanced sandboxed benchmarks and for checks that execute code.

## A first run

From a checkout, on a Mac:

```bash
brew install llama.cpp
python3 -m pip install -e ./python/runner-core
infergrade doctor --execution-mode local_native
infergrade benchmark-local \
  --model-file /absolute/path/model.gguf \
  --llama-cpp-cli-path "$(which llama-cli)" \
  --llama-cpp-server-path "$(which llama-server)" \
  --use-case general_assistant --tier canary
```

This asks a short set of questions, times a short chat and writes a report on this machine. Nothing is uploaded.
[First run](docs/first-run.md) explains the output and the way through the Hub:

```bash
infergrade pair --start     # approve this machine in the browser, then queue runs from the Hub
```

## Where to go next

| You want to | Read |
|---|---|
| Use the desktop app | [Desktop app](docs/desktop.md) |
| Know what the benchmarks measure | [Benchmarks](docs/benchmarks.md) |
| Get one number for how capable a model file is | [Capability index](docs/capability-index.md) |
| Find out what a smaller quantization costs | [Comparing setups](docs/comparing-setups.md) |
| Measure speed and what fits in memory | [Speed and capacity](docs/speed-and-capacity.md) |
| Check whether your GPU is supported | [Runtimes and GPUs](docs/runtimes.md) |
| Fix a failed pairing, run or upload | [Troubleshooting](docs/troubleshooting.md) |
| See every command | [Command line](docs/reference/cli.md) |

[All documentation](docs/README.md)

## Privacy

Local runs stay local. A Hub run uploads its result bundle, and the raw replies stay on your machine. Model files, paths
and tokens for Hugging Face are never uploaded. See [Hub jobs](docs/hub-jobs.md).

## Develop

[CONTRIBUTING.md](CONTRIBUTING.md) has the policy and style, [AGENTS.md](AGENTS.md) the commands and rules in short, and
[ARCHITECTURE.md](ARCHITECTURE.md) the design. The tests run with:

```bash
./scripts/test_all.sh
```

Report vulnerabilities as [SECURITY.md](SECURITY.md) describes. Never put tokens or private run files into an issue.

## Licence

[Apache License 2.0](LICENSE). Vendored benchmark code and data are listed in
[third-party licences](docs/contributing/third-party-licenses.md).
