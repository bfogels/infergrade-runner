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
- [Methodology](local_benchmark_methodology.md): how to read a result, and what it cannot show
- [How the local scores are made](local_capability_score.md)

## What is supported, and how safe it is

- [Runtimes and GPUs](runtimes.md): systems, cards, llama.cpp builds
- [Windows with NVIDIA](windows_nvidia_cuda_beta.md): the state of the preview, and its failure codes
- [Managed llama.cpp runtime](managed_llama_cpp_runtime.md): how a build is verified, locked and recorded
- [Sandbox](sandbox.md): how code that a model wrote is run

## Reference

- [Command line](reference/cli.md): every command and option. Generated
- [Benchmark catalog](reference/benchmark-catalog.md): every check and question panel. Generated
- [Schemas](reference/schemas.md): the fields of requests, results and bundles. Generated
- [Agent API](reference/agent-api.md): the Hub's HTTP API for programs
- [Input and output spec](input_output_spec.md): what a run takes and what a bundle holds

## The contract

For the Hub and other programs that read Runner's results. These pages ship with the contract bundle.

- [Contract ownership](contract_ownership.md): who may change what, and how it is versioned
- [Execution schemas](schema_draft.md): where to look for which data
- [Model and quantization identity](model_quant_identity.md)
- [Memory fit policy](artifact_memory_fit_policy.md)
- [Reading benchmark coverage](coverage_expansion_v0_3_5.md)
- [Device authorization](runner_device_authorization.md): how a machine is paired
- [Observed runtime](observed_runtime_v1.md) and [observed quick suite](observed_quick_suite_v1.md): testing a server that already runs
- [Item timings](task_timing_observations.md) and [placement receipts](runtime_placement_artifacts.md)
- [NVIDIA device policy](native_cuda_device_policy.md) and [device choice for one job](native_cuda_job_choices.md)
- [Signed runtime catalog](runtime_catalog_operations.md): its security model, rollback and revocation
- Pages that the ones above link to: [chat template preset](model_chat_template.md),
  [benchmark legitimacy](benchmark_legitimacy_program.md) and [benchmark integrity, August 2026](benchmark_integrity_2026-08-19.md)

## Contribute

- [Adding a benchmark](contributing/adding-a-benchmark.md)
- [Benchmark citations](benchmark_citations.md): which benchmarks new model cards cite
- [Releasing](contributing/releasing.md)
- [Desktop distribution](contributing/desktop-distribution.md)
- [Runtime updates](contributing/runtime-updates.md): llama.cpp pins and the signed catalog
- [Third-party licences](contributing/third-party-licenses.md)
- [Architecture](../ARCHITECTURE.md), [contributing](../CONTRIBUTING.md) and [the short version of commands and rules](../AGENTS.md)
