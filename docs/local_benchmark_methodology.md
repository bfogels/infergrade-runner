# Methodology: how to read a result

Runner produces reproducible local results that help you choose a setup. They are not a leaderboard and not a general measure of a model's quality.

- [What a setup is](#what-a-setup-is) and [what an interval covers](#scores-and-intervals). For the rest see [comparing setups](comparing-setups.md)
- The terms of the result contract: [evidence lanes](#evidence-lanes), [surfaces](#capability-surfaces), [states](#state-semantics), [confidence labels](#confidence-labels) and [maturity](#benchmark-maturity)

## What A Setup Is

A setup is a model file **and how it is served**: the exact file with its quantization, the engine build, context, sampler, thinking, reply limit, number of requests at once and the hardware. A score belongs to a setup. Change one part and it is another setup, which can score differently.

Speed belongs to the machine. How good the answers are mostly belongs to the file and its settings, but asking several questions at once or on another card can change single replies.

## Scores And Intervals

A score from 50 or 200 questions is an estimate. Runner shows a 95% interval with it. The interval covers the choice of questions and the chance in one draw of each answer. It does not cover what a whole run shares, such as another build or a busy machine. Only a repeat of the whole run shows that.

- Two overlapping intervals do not show that two setups are equal, and two scores a few points apart do not show that they differ. Compare them [question by question](comparing-setups.md).
- A reply that was cut off at its limit usually counts as wrong. Look at how many there were.
- Questions without a grade are named. A few count as not right, and more leave the run without a score.

## Evidence Lanes

Runner uses four evidence lanes:

- `smoke`: a minimal execution check. It can show that a setup runs, but cannot support quality conclusions.
- `decision`: a small local sample that can help choose a setup for one use case on one machine.
- `reference`: deeper local evidence with stronger fixture, duration, and scoring controls.
- `gold`: high-legitimacy evidence that requires stronger dataset, scoring, sandbox, provenance, and maintainer-review controls before product claims become strong.

The terms `gold/curated` and `curated/gold` are retired. If evidence is curated, that is provenance or review metadata; the evidence lane remains `gold`.

## Capability Surfaces

Capability artifacts declare one primary surface:

- `local_assistant_capability`: instruction following, structured output, conversational retention, and assistant behavior.
- `local_coding_capability`: code generation, repair, structured patch output, and bounded repo-edit tasks.
- `local_reasoning_capability`: exact-answer, multiple-choice, or structured reasoning checks.
- `quant_fidelity`: quant-to-quant fidelity signals such as perplexity or controlled reference outputs.
- `deployment_fitness`: runtime, latency, throughput, memory, stability, and local hardware fit.

These surfaces are not combined into a global intelligence score. A model can be fast but weak on a capability lane, or capable but too slow for a user’s hardware.

## Artifact Contract

The Runner-owned `capability_run` artifact is distinct from `native_first_run` and from product-facing result records. The schema lives at `schemas/json/capability_run.schema.json` and requires:

- evidence lane, surface, evidence grade, confidence label, and experimental flag
- task family, prompt/task version, fixture or dataset revision, scoring policy, scorer type, and repetitions
- model, runtime, hardware, and generation-preset provenance
- summary state, score dimension, score where applicable, duration, TTFT, tokens/sec, and token counts when available
- per-task state, output artifact pointer, score where applicable, scorer metadata, timing, token counts, and failure class
- manifest, raw output paths, scoring output paths, and supporting file paths
- supported and unsupported claim boundaries

Every artifact must remain useful without Hub. Hub may summarize or compare, but Runner owns execution truth.

Runner may also emit a `capability_summary` artifact at `artifacts/capability/capability_summary.json`. The summary is a bundle-level index and explanation layer over one or more `capability_run` artifacts. It is meant to help users and Hub locate evidence, see missing or failed surfaces, and choose the next benchmark action. It does not replace raw `capability_run` artifacts and must not compute a global assistant/coding/reasoning/intelligence score.

## State Semantics

Capability states are explicit:

- `scored`: the task or run produced a trustworthy score under its scoring policy.
- `partial`: only part of the planned lane scored.
- `failed`: Runner attempted the task or run, but execution, generation, scoring, sandboxing, or runtime setup failed.
- `skipped`: the task or lane was intentionally disabled or excluded.
- `not_yet_benchmarked`: the surface is meaningful, but no benchmark execution happened.
- `not_comparable`: the task or run cannot be compared under the declared protocol.

Failed, skipped, and not-comparable states must not be collapsed into zero scores unless the declared scoring policy explicitly says that is correct.

## Confidence Labels

Confidence labels describe evidence weight, not prestige:

- `single_smoke`
- `thin_local_sample`
- `repeated_local_sample`
- `sampled_reference`
- `stronger_local_sample`
- `gold`

Runner must not automatically promote evidence into a stronger confidence label just because a score is high. Promotion requires the corresponding protocol controls, sample size, repetition, and validation gates.

For local decision-lane summaries, `thin_local_sample` remains the default confidence label. Repeating the same local lane may support `repeated_local_sample`, but it still does not make the evidence a reference sample, gold evidence, or public leaderboard claim.

## Benchmark Maturity

Evidence lane says what kind of evidence a result belongs to. Benchmark maturity says how legitimate the benchmark implementation currently is.

Runner catalog maturity levels are:

- `planned`
- `thin_local_sample`
- `strong_local_candidate`
- `reference_candidate`
- `reference_runnable`
- `gold_candidate`
- `gold_runnable`

The maturity status is declared in `schemas/capability_catalog.json` and listed with [the benchmark catalog](reference/benchmark-catalog.md). A thin local sample stays thin even if the score is high. A reference or gold claim requires the corresponding fixture, harness, scoring, artifact, sandbox, access, and review gates.

Reaching every available point means the benchmark ceiling was reached, not that the model is perfect. A component that repeatedly saturates across materially different models must be demoted to diagnostic-only evidence or replaced. Its raw completion result may remain visible, but it must not keep headline-score weight merely for continuity.

## Local-First Protocol

Every runnable check should capture:

- prompt/task version
- fixture or dataset revision
- model artifact identity and quant identity where available
- runtime/backend version and selected runtime channel
- hardware snapshot
- generation preset
- repetition count
- scoring method and scorer version
- raw outputs and scoring artifacts
- duration, input/output tokens, TTFT, tokens/sec, failures, and partials where available

Docker or Podman can be used for lanes that truly require sandboxing, but native first-run and first local capability answers should not silently become Docker-only.

## Deployment time to first token

For llama.cpp deployment profiles, Runner measures the time from sending a request until the client receives the first nonempty answer content. Whitespace counts. A role, a token counter or reasoning alone does not count. The measurement ends before the app displays the text.

Runner reports the median and 95th percentile only when every successful measured request has a finite, positive observation after rounding to hundredths of a millisecond. Otherwise both fields are empty. Warmup requests do not count.

Earlier records can include estimates from prompt processing and average decoding time without identifying which requests used them. Treat those values as reported times with unknown measurement methods.

## Claim Boundaries

Local capability artifacts may support narrow statements like:

- this setup completed a pinned local assistant task set
- this setup produced deterministic structured outputs for the declared fixtures
- this setup had the recorded latency and token throughput on this hardware
- this quant artifact produced the recorded fidelity signal under the declared scorer
- this quant artifact is directly comparable only to runs with the same family, checkpoint, tokenizer, corpus revision, and protocol id

They do not support claims like:

- globally best model
- public leaderboard evidence
- broad assistant intelligence
- cross-family quant or model-quality ranking from perplexity alone
- decision-grade evidence without implemented thresholds and gates
- public gold evidence without gold controls and maintainer review
