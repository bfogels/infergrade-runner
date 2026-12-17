# Which items did two saved runs pass and fail? (experimental, offline)

Status: **experimental**. Not a top-level CLI command, not a Runner contract or schema, and no Hub or upload path. It answers one question from results two finished runs already saved: on the benchmark items both runs scored, how many did both pass, both fail, and only one of them pass?

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B          # counts as text
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B --json   # the same counts as JSON
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B --benchmark mmlu_pro_reference_v1
```

`RUN_A` and `RUN_B` are directories. Each is either a saved run bundle directory (the one holding `artifacts/capability/<benchmark>/`) or one capability artifact directory (the one holding `capability_run.json`). Every `capability_run` record found under the directory is read. A is the first directory and B the second; the tool never decides which one is the reference.

It reads only `capability_run` records and, in a run bundle, the `summary.json` beside each one. It never opens `predictions.jsonl`, `cases.jsonl` or `samples.jsonl`, so it never reads a prompt or an answer. It loads no model, re-scores nothing and contacts no service.

**Exit status:**
- `0`: a result was printed, including when every benchmark was refused.
- `2`: a directory could not be read, held no capability run record, or a `--benchmark` value is not a benchmark id. Nothing is compared.

## What it reports

For each benchmark both runs hold, after the checks below:

| Count | Meaning |
|---|---|
| items in the panel | Items the benchmark selected (the same in both runs) |
| scored in both runs | Items with a saved pass or fail in A and in B. Only these are paired |
| passed in both / failed in both | The two agreeing cells |
| passed in A only / passed in B only | The two disagreeing cells |
| A passed / B passed, of those scored in both | Each run's own pass count on the paired items |

The counts are those of `describe_paired` in [paired analysis](paired_analysis.md) (`infergrade.experimental.paired_counts.v0`), with A as its reference and B as its candidate. The JSON output carries that record under `paired_counts`, without its `answer_churn` block: this reader does not read answers, so it has no option changes to count.

### What a pass is

Nothing is re-scored. The reader uses the per-item `tasks` the Runner wrote into `capability_run.json`:

- `state: scored` with `score` 1 is a pass, and with `score` 0 is a fail. That includes answers the benchmark's own scorer counts as wrong, such as a malformed multiple-choice answer.
- Any other state (`failed`, `partial`, `not_comparable`, `skipped`, `not_yet_benchmarked`) is **missing evidence**: generation failed, the output was quarantined, or the item did not run. Such an item is left out of the pairs in both runs and is never counted as a fail. The counts are then marked `partial`, the text output says how many items each run left unscored, and the paired counts are not a result for the whole panel.

EvalPlus records must also follow their scoring policy's pass rule for the base and plus test suites, checked by the calibration reader's own code.

### When a benchmark is not paired

A benchmark is listed under "Not paired" with one reason and no counts:

| Reason | Meaning |
|---|---|
| `only_in_run_a`, `only_in_run_b` | The other run holds no record for this benchmark |
| `not_found` | A requested `--benchmark` is in neither run |
| `ambiguous_benchmark` | A run holds more than one record for the benchmark. Repeats are separate runs and are never pooled or chosen between |
| `benchmark_excluded` | The capability catalog keeps this benchmark out of evidence (quarantined, canary-only, qualification-only or planned) |
| `artifact_not_admissible` | The calibration reader would reject the record: not the current artifact version, schema or count errors, an EvalPlus pass-rule violation, or in a bundle a missing or contradicting `summary.json`. Only the number of errors is printed |
| `missing_identity` | No usable run id, fixture revision (`unknown` counts as none), scoring policy or generation preset id |
| `non_binary_item_scores` | A scored item has a score other than 0 or 1 |
| `no_scored_items` | One run scored no item at all |
| `protocol_mismatch` | The `protocol` blocks or generation settings differ. `differs` names the fields |
| `scorer_mismatch` | The scorer type, the scoring policy, or the policies items were graded with differ |
| `item_mismatch`, `duplicate_item`, `same_run` and the other [paired analysis refusals](paired_analysis.md#refusals) | As defined there. `same_run` means both records carry the same `capability_run_id` |

Identity is checked this way:

- **Benchmark**: `protocol.task_version`. A record without one is counted as "names no benchmark" and is not read; the benchmark is never guessed from a path or a shape. The native IFEval writer omits this field today, so **IFEval records are not compared**.
- **Fixture, selection and generation**: the whole `protocol` block except the two scorer fields, plus `subject.generation_preset` and `subject.generation_policy`, must be equal. That covers `fixture_revision`, `source_fixture_revision`, `dataset_revision`, `selection_sha256` and its algorithm, `case_count`, `prompt_version`, sampling policy and any generation policy fingerprint. The runtime, backend and hardware are **not** part of this check.
- **Scorer**: `protocol.scorer_type`, `protocol.scoring_policy` and the set of scorer type and policy pairs recorded on scored items.
- **Items**: the item ids must be the same set in both runs.

### Same model or not

Each paired benchmark states how the two records relate, from `subject.model` alone:

| Relation | Condition |
|---|---|
| `same_model_different_quant` | The same model reference (case ignored) and two different canonical quantization labels (`quant_v1`, see [model and quant identity](model_quant_identity.md)) |
| `same_model_same_file` | The same model reference and the same file hash |
| `same_model_quant_unconfirmed` | The same model reference, but a label is missing, unknown or equal |
| `cross_model` | Different model references. The text output says CROSS-MODEL and that it is not a comparison of two quantizations of one model |
| `model_unrecorded` | A record has no model reference |

The model reference is what each run was given. It is not verified against the files, so the lineage passed to `describe_paired` is `claimed` at most, and the output says to describe any difference as between these two files. Capability run records do not carry a model family or checkpoint id (only the perplexity record does), so none is compared. Model references, file names and paths are never printed; only the canonical quantization labels are.

## What it does not claim

- **No statistical comparison.** The output has no test, no interval, no rate difference and no label. The `compare_paired` estimates and labels are deliberately not exposed here, not even behind a flag: [paired analysis](paired_analysis.md) keeps them internal until their interval coverage and decision rules have been checked by simulation. It does not say the runs match, that one is ahead, or that nothing was lost. A few items passed by only one run is what two repeats of the same file can also produce.
- **No effect of quantization.** Even for `same_model_different_quant` the counts describe two files in two runs. Sampling noise, runtime, backend and hardware can differ between the runs and are not checked.
- **No whole-panel result when partial.** Unscored items are missing evidence.
- **No pooling** across benchmarks, repeats or runs, and no overall score.
- **Nothing beyond these two runs**: not other machines, runtimes, panels or prompts.
- Small counts can identify individual responses. Review the output before sharing it.

## Limits

- Benchmarks without pass/fail item outcomes are refused, including the perplexity reference, whose one item carries a perplexity.
- Only current (`0.1.1`) capability run records are read; older ones are `artifact_not_admissible`.
- The reader trusts the saved item outcomes. It cannot detect a run whose records were edited consistently.
- The reader imports the calibration reader's private admission checks, so the two readers accept the same records. The output format `infergrade.experimental.paired_compare.v0` has no schema and may change.
