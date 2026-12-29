# Documentation

New here? [Install](install.md), then do a [first run](first-run.md).

## Use Runner

- [Install](install.md): the desktop app, a Linux server, a source checkout
- [First run](first-run.md): one result, on your own and with the Hub
- [Desktop app](desktop.md): what each part of the app does
- [Hub jobs](hub-jobs.md): pair a machine, take jobs, pause, and what is sent
- [Troubleshooting](troubleshooting.md): by symptom

## Measure

- [Benchmarks](benchmarks.md): what can be asked, and how to choose
- [Capability index](capability-index.md): one number for a model file
- [Comparing setups](comparing-setups.md): what a smaller quantization costs, and how many questions it takes to tell
- [Speed and capacity](speed-and-capacity.md): how fast, what fits, and how many at once
- [Methodology](methodology.md): how scores are made, how to read them, and what they cannot show

## What is supported, and how safe it is

- [Runtimes and GPUs](runtimes.md): systems, cards, llama.cpp builds, how a build is checked, and
  [Windows with NVIDIA](runtimes.md#windows-with-nvidia)
- [Sandbox](sandbox.md): how code that a model wrote is run

## Reference

- [Command line](reference/cli.md): every command and option. Generated
- [Benchmark catalog](reference/benchmark-catalog.md): every check and question panel. Generated
- [Schemas](reference/schemas.md): the fields of requests, results and bundles. Generated
- [Agent API](reference/agent-api.md): the Hub's HTTP API for programs
- [Requests and result bundles](reference/run-bundle.md): what a run takes and writes, and the rules for reading it
- [Device authorization](reference/device-authorization.md): how a machine is paired

## Contribute

- [Adding a benchmark](contributing/adding-a-benchmark.md)
- [The contract](contributing/contracts.md): who decides what, and how to change a schema
- [Releasing](contributing/releasing.md)
- [Desktop distribution](contributing/desktop-distribution.md)
- [Runtime updates](contributing/runtime-updates.md): llama.cpp pins and the signed catalog
- [Third-party licences](contributing/third-party-licenses.md)
- [Architecture](../ARCHITECTURE.md), [contributing](../CONTRIBUTING.md) and [the short version of commands and rules](../AGENTS.md)
