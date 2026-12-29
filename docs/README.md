# Runner Documentation

Start with [installation](../README.md) or the [headless quickstart](headless_quickstart.md).
For a hosted run, [pair Desktop](desktop_browser_pairing.md) and check
[Activity](desktop_machine_activity.md). For a local run without an account,
see [private benchmarks](desktop_private_benchmark.md).

## Getting Started & Usage

- [First User Quickstart](first_user_quickstart.md)
- [First Outside User Path](first_outside_user_path.md)
- [Decision Workflow](decision_workflow.md)
- [Run Jobs](run_jobs.md)
- [Runner Recovery](recovery.md)
- [Agent API](agent_api.md)
- [Bounded Agent Autopilot](bounded_agent_autopilot.md)

## Desktop

- [Model discovery](desktop_model_discovery.md) and [Hugging Face credentials](desktop_hugging_face_credentials.md)
- [Download limits and cache controls](desktop_cache_controls.md)
- [Pause new benchmarks](desktop_admission.md) and [background operation](desktop_background_running.md)
- [Open at login](desktop_startup.md) and [finish notifications](desktop_finish_notifications.md)
- [Results from Home](desktop_home_results.md) and [results from Activity](desktop_result_navigation.md)

## Architecture

- [Follow a queued job](../ARCHITECTURE.md#follow-a-queued-job)
- [Desktop packaging and worker responsibilities](../ARCHITECTURE.md#rust-workspace)
- [Runner vs Hub](runner_vs_hub.md)

## Benchmarks & Scoring

- [Capability Benchmarks](capability_benchmarks.md)
- [Reading benchmark coverage](coverage_expansion_v0_3_5.md)
- [Paired difference (experimental)](paired_difference.md)
- [Planned comparison of several setups (experimental)](planned_comparison.md)
- [Public benchmark lane (experimental)](public_harness_lane.md)
- [HELMET fixed-passage questions (experimental)](helmet_rag.md)
- [BFCL multi-turn and the audit of its checker (experimental)](bfcl_multi_turn.md)
- [BFCL single-turn (experimental)](bfcl_single_turn.md)
- [LiveCodeBench (experimental)](livecodebench.md)
- [tau2-bench retail, with a second model as the customer (experimental)](tau2.md)
- [AutomationBench, business tasks in simulated apps (experimental)](automation_bench.md)
- [Document questions at a chosen load (experimental)](document_questions.md)
- [KV cache precision (experimental)](kv_cache_precision.md)
- [Endpoint performance (experimental)](endpoint_performance.md)
- [Engine qualification (experimental)](engine_qualification.md)
- [Endpoint tuner (experimental)](endpoint_tuner.md)
- [Server packet A (experimental)](server_packet_a.md)
- [Server packet B (experimental)](server_packet_b.md)
- [Capability index components (draft rules, experimental)](index_components.md)
- [Run the capability index (experimental candidate)](capability_index_run.md)
- [Which benchmarks do new model cards cite? (experimental)](benchmark_citations.md)
- [What another setup of the same model loses (experimental)](setup_effects.md)
- [Reply budget: how much of a score depends on the reply limit (experimental)](reply_budget.md)
- [Speed report: how fast this machine serves a model, in a few minutes (experimental)](speed_report.md)
- [Speed grid: how fast this machine runs a model, and what fits (experimental)](speed_grid.md)
- [Server session: one command runs a queue of these on the two-GPU server (experimental)](server_session.md)
- [MRCR as a long-context component (experimental)](mrcr.md)
- [Local Benchmark Methodology](local_benchmark_methodology.md)
- [Local Capability Score](local_capability_score.md)
- [Benchmark Legitimacy Program](benchmark_legitimacy_program.md)
- [Stronger Evidence Lane Gates](stronger_evidence_lane_gates.md)
- [Paired Compare (experimental)](paired_compare.md)
- [Performance Estimation](performance_estimation.md)
- [Performance Estimation API](performance_estimation_api.md)
- [Artifact Memory-Fit Policy](artifact_memory_fit_policy.md)
- [Quant Divergence (experimental)](quant_divergence.md)
- [Context Capacity Estimate (experimental)](context_capacity.md)
- [Document-Chat Timing Session from Two Local Model Files (experimental)](file_choice_live.md)
- [Local Evidence Dogfood](local_evidence_dogfood.md)
- [Demo Evidence Fixtures](demo_evidence.md)
- [End-to-End Proof Path](end_to_end_proof_path.md)

## Runtimes & Platforms

- [llama.cpp Runtime Compatibility](llama_cpp_runtime_compatibility.md)
- [Managed llama.cpp Runtime](managed_llama_cpp_runtime.md)
- [Runtime selector schema](../schemas/json/runtime_selector.schema.json) and [example](../schemas/examples/runtime_selector.macos_metal_managed.json)
- [CUDA device selection](native_cuda_device_selection.md)
- [Confining a command on Linux without Docker (experimental)](confine_linux.md)
- [Windows NVIDIA CUDA Beta](windows_nvidia_cuda_beta.md)
- [Apple Silicon Private Beta Runbook](apple_silicon_private_beta_runbook.md)

## Contracts & Schemas

- [Contract Ownership](contract_ownership.md)
- [Input/Output Spec](input_output_spec.md)
- [Execution schema reference](schema_draft.md)

## Operations & Release

- [Release Process](release_process.md)
- [Runtime catalog operations](runtime_catalog_operations.md)
- [Continuous integration](ci_cd.md)
- [Release Gate](release_gate.md)
- [Public Release Checklist](public_release_checklist.md)
- [Desktop Runner Distribution](desktop_runner_distribution.md)
- [Third-Party License Audit](third_party_license_audit.md)
