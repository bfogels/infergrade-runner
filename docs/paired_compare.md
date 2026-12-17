# Which items did two saved runs pass and fail? (experimental, offline)

Status: **experimental**. Not a top-level CLI command, not a Runner contract or schema, and no Hub or upload path. It answers one question from results two finished runs already saved: on the benchmark items both runs scored, how many did both pass, both fail, and only one of them pass?

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B          # counts as text
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B --json   # the same counts as JSON
PYTHONPATH=python/runner-core/src python3 -m infergrade.paired_compare RUN_A RUN_B --benchmark mmlu_pro_reference_v1
```

`RUN_A` and `RUN_B` are directories. Each is either a saved run bundle directory (the one holding `artifacts/capability/<benchmark>/`) or one capability artifact directory (the one holding `capability_run.json`). Every `capability_run` record found under the directory is read. A is the first directory and B the second; the tool never decides which one is the reference.

What it opens: every `*.json` file under each directory is parsed (the calibration reader's loader does this), and everything that is not a `capability_run` record is discarded unused, apart from the `summary.json` beside a record. That sibling summary is used wherever the record sits: in a run bundle (`artifacts/capability/<benchmark>/`) or in a directory of any other name, such as a moved or renamed artifact directory. In a run bundle the summary must exist; elsewhere a missing one is not an error. No `.jsonl` file is opened, so `predictions.jsonl`, `cases.jsonl` and `samples.jsonl` are never read. A `capability_run` record can itself carry per-item `predicted` and `expected` fields; they are parsed with the rest of the file and then ignored. Only each item's id, state, score, scorer fields and output token budget are used, so no prompt or answer reaches the counts or the output. It loads no model, re-scores nothing and contacts no service.

A `*.json` file that cannot be parsed, including one nested too deeply, is not silently dropped: the number of such files in each run is reported in the text output and as `unreadable_json_files` in the JSON (a count only, no path). If one of them was a `capability_run.json`, its benchmark shows as held by the other run only.

**Exit status:**
- `0`: a result was printed, including when every benchmark was refused.
- `2`: a directory could not be read, held no capability run record, held a `summary.json` nested too deeply to parse, or a `--benchmark` value is not a benchmark id. Nothing is compared. The message says whether it was run A or run B and never prints a path.

## What it reports

For each benchmark both runs hold, after the checks below:

| Count | Meaning |
|---|---|
| items in the panel | Items the benchmark selected (the same in both runs) |
| scored in both runs | Items with a saved pass or fail in A and in B. Only these are paired |
| passed in both / failed in both | The two agreeing cells |
| passed in A only / passed in B only | The two disagreeing cells |
| A passed / B passed, of those scored in both | Each run's own pass count on the paired items |

The counts are computed by `describe_paired` in [paired analysis](paired_analysis.md) (`infergrade.experimental.paired_counts.v0`), but that record is **not** copied into the output. The reader copies out a fixed list of fields and nothing else.

### What the JSON carries

Top level: `format`, `experimental`, `statement`, `benchmarks`, and `runs.a` / `runs.b` with `capability_runs`, `unidentified_records` and `unreadable_json_files` (all counts).

For each paired benchmark:

| Field | Content |
|---|---|
| `benchmark_id`, `status` | The benchmark id and `compared` |
| `relation`, `quantization.a`, `quantization.b` | See "Same model or not" below |
| `identity` | `fixture_revision`, `scoring_policy`, `generation_preset_id` as recorded; `output_token_budget_base` (the base per-item budget both runs share, or null); `output_token_budget_compared` (false when no output token budget was recorded in both runs, so none was compared) |
| `counts` | `items_in_panel`, `items_compared`, `items_not_compared`, `unscored_in_a`, `unscored_in_b`, `both_passed`, `both_failed`, `passed_in_a_only`, `passed_in_b_only`, `a_passed_of_compared`, `b_passed_of_compared`, `items_at_other_budget_a`, `items_at_other_budget_b` (integers) and `partial` (true or false) |
| `paired_counts.record_type` | `infergrade.experimental.paired_counts.v0`, the format the counts were computed with |
| `paired_counts.complete` | True when every item was scored in both runs |
| `paired_counts.lineage` | `claimed` or `unknown`; see below |
| `paired_counts.run_ids.run_a`, `.run_b` | Each record's `capability_run_id`, printed as recorded (for example `caprun_mmlu_pro_reference_v1_d2d2115b5c`) |
| `paired_counts.panel_fingerprint` | Hash of the item ids |
| `paired_counts.protocol_fingerprint`, `paired_counts.scorer_fingerprint` | Hashes of the identity this reader compared (see "Identity is checked this way") |

A refused benchmark has `benchmark_id`, `status: refused`, `reason`, and where they apply `run` (`a` or `b`), `state` and `stated_by`, `error_count`, or `differs`.

The JSON has no rate, no accuracy, no difference between the runs, no net change and no direction. The `delta_points`, `direction`, `correctness_changes.net`, `absolute.*.accuracy` and `accuracy_points` fields of the `describe_paired` record are left out, and nothing is keyed `reference` or `candidate`: the runs are `a` and `b` only. There is no `answer_churn` either, because this reader does not use answers.

### What a pass is

Nothing is re-scored. The reader uses the per-item `tasks` the Runner wrote into `capability_run.json`:

- `state: scored` with `score` 1 is a pass, and with `score` 0 is a fail. That includes answers the benchmark's own scorer counts as wrong, such as a malformed multiple-choice answer.
- An item in any other state (`failed`, `partial`, `not_comparable`, `skipped`, `not_yet_benchmarked`) is **missing evidence**: generation failed, the output was quarantined, or the item did not run. Such an item is left out of the pairs in both runs and is never counted as a fail. The output then has `partial: true`, the text says how many items each run left unscored, and the paired counts are not a result for the whole panel.

That is about single items inside a run that was scored as a whole. A run whose own record, or whose sibling `summary.json`, says the benchmark as a whole was not scored is not paired at all, even when its items are all `scored`: see `run_not_scored` below.

EvalPlus records must also follow their scoring policy's pass rule for the base and plus test suites, checked by the calibration reader's own code.

### When a benchmark is not paired

A benchmark is listed under "Not paired" with one reason and no counts:

| Reason | Meaning |
|---|---|
| `only_in_run_a`, `only_in_run_b` | The other run holds no record for this benchmark |
| `not_found` | A requested `--benchmark` is in neither run |
| `ambiguous_benchmark` | A run holds more than one record for the benchmark. Repeats are separate runs and are never pooled or chosen between |
| `benchmark_excluded` | The capability catalog keeps this benchmark out of evidence (quarantined, canary-only, qualification-only or planned), or it is `perplexity_reference_v1`. Perplexity is a separate metric, not a pass or fail, and is refused by its id whatever its value, including exactly 1.0 |
| `artifact_not_admissible` | The record fails a check shared with the calibration reader: not the current artifact version, schema or count errors, an EvalPlus pass-rule violation, or a `summary.json` beside it that is unreadable or contradicts it (a different benchmark id, score or scoring policy, or a status other than `completed`). In a run bundle a missing `summary.json` counts too. Only the number of errors is printed |
| `run_not_scored` | One run did not score the benchmark as a whole. Either the record's own `summary.state` is not `scored` (`failed`, `partial`, `not_comparable`, `skipped`, `not_yet_benchmarked`), or the `summary.json` beside the record (in a bundle or in any other directory) has status `failed`, `partial`, `degraded` or `not_comparable`. The output names the run (A or B) and the state word, and `stated_by` says which of the two files said so. The run is refused even when every item in it is `scored`. A state that is not one of the known words prints as `unrecognised` |
| `missing_identity` | No usable run id, fixture revision (`unknown` counts as none), scoring policy or generation preset id |
| `non_binary_item_scores` | A scored item has a score other than 0 or 1 |
| `no_scored_items` | One run scored no item at all |
| `protocol_mismatch` | The `protocol` blocks or the recorded generation fields differ. `differs` always names at least one field, for example `protocol.fixture_revision`, `subject.generation_preset`, `tasks.output_token_budget` or `summary.output_token_budget`. Values are compared by their JSON text, so `64` and `64.0` are a mismatch. With a `run` (A or B) and `tasks.output_token_budget`, it means that run alone has no single base budget (see below), not that the two runs differ |
| `scorer_mismatch` | The scorer type, the scoring policy, or the policies items were graded with differ |
| `item_mismatch`, `duplicate_item`, `same_run` and the other [paired analysis refusals](paired_analysis.md#refusals) | As defined there. `same_run` means both records carry the same `capability_run_id` |

Identity is checked this way:

- **Benchmark**: `protocol.task_version`. A record without one is counted as "names no benchmark" and is not read; the benchmark is never guessed from a path or a shape. The native IFEval writer omits this field today, so **IFEval records are not compared**.
- **Fixture and selection**: the whole `protocol` block except the two scorer fields must be equal. That covers `fixture_revision`, `source_fixture_revision`, `dataset_revision`, `selection_sha256` and its algorithm, `case_count`, `prompt_version` and the sample policy.
- **Generation**: only what the record states. That is `subject.generation_preset` (in today's records a preset id and `max_tokens`, nothing more), `subject.generation_policy` when a record has one (today's pass/fail benchmarks do not), and the output token budget as described next. Temperature, seed, chat template, stop sequences and thinking settings are compared only as far as the preset id stands for them.
- **Output token budget**: the Runner can retry a single item at a larger budget, so the per-item `output_token_budget` values are not compared item by item or as a set. What must match is each run's **base budget**: the value carried by more than half of the items that carry one (`tasks.output_token_budget`).
  - Runs with the same base budget pair even if they retried different items, or one retried an item and the other did not. Items that ran at another budget are paired like every other item, never treated as missing, and their number is reported per run (`items_at_other_budget_a`, `items_at_other_budget_b`, and a text line when either is above zero). No item id is printed. The counts then mix items generated at different budgets; the reader does not separate them.
  - A run is refused, naming `tasks.output_token_budget` and the run, when it has no such majority value, when only some of its scored items carry a budget, or when a budget is not a non-negative integer. An item that was never scored may lack a budget.
  - Different base budgets are refused, as is a pair where only one run has per-item budgets.
  - `summary.output_token_budget` is also compared when both records give a value (the Runner leaves it null when items ran at more than one budget). `summary.output_token_budget_min` and `_max` are compared only when neither run has per-item budgets; with per-item budgets they only restate a retried item, which is reported as a count instead.
  - When neither a per-item budget nor a shared summary budget exists, the benchmark is still paired and the output says that no output token budget was recorded in both runs, so none was compared. Old records are not refused for this alone.
- **Not compared**: backend flags, the runtime and its build, the runner version, and hardware. Two runs that differ in any of these still pair.
- **Scorer**: `protocol.scorer_type`, `protocol.scoring_policy` and the set of scorer type and policy pairs recorded on scored items.
- **Items**: the item ids must be the same set in both runs.

### Same model or not

Each paired benchmark states how the two records relate, from `subject.model` alone. The recorded file hash is checked first, then the model reference. The first matching row applies:

| Relation | Condition |
|---|---|
| `same_model_same_file` | The same file hash and the same model reference (case ignored) |
| `same_file_reference_unrecorded` | The same file hash, and neither run records a model reference. The text says so and does not say the references differ |
| `same_file_different_reference` | The same file hash, but the model references differ as recorded (for example `org/name` in one run and `name` in the other, or a reference in one run only). The text says the file hash is the same and the references differ; it does not say the models differ |
| `model_unrecorded` | No equal file hash, and a record has no model reference |
| `cross_model` | No equal file hash, and the model references differ as recorded. The text says the runs record different model references, not verified against the files. It makes no claim about whether the files come from one model: a renamed reference to the same model looks the same here |
| `same_model_different_quant` | The same model reference and two different canonical quantization labels (`quant_v1`, see [model and quant identity](model_quant_identity.md)) |
| `same_model_quant_unconfirmed` | The same model reference, but a label is missing, unknown or equal |

The model reference is what each run was given, and the file hash is what each run recorded. Neither is verified here, so the lineage is `claimed` for the five `same_...` relations and `unknown` otherwise, and the output says to describe any difference as between these two files. Capability run records do not carry a model family or checkpoint id (only the perplexity record does), so none is compared. Model references, file names and paths are never printed; only the canonical quantization labels are.

## What it does not claim

- **No statistical comparison.** The text and JSON output have no test, no interval, no rate, no rate difference and no label. The `compare_paired` estimates and labels are deliberately not exposed here, not even behind a flag: [paired analysis](paired_analysis.md) keeps them internal until their interval coverage and decision rules have been checked by simulation. It does not say the runs match, that one is ahead, or that nothing was lost. A few items passed by only one run is what two repeats of the same file can also produce.
- **No effect of quantization.** Even for `same_model_different_quant` the counts describe two files in two runs. Sampling noise, runtime, backend flags, runner version and hardware can differ between the runs and are not checked.
- **No whole-panel result when partial.** Unscored items are missing evidence.
- **No pooling** across benchmarks, repeats or runs, and no overall score.
- **Nothing beyond these two runs**: not other machines, runtimes, panels or prompts.
- Small counts can identify individual responses. Review the output before sharing it.

## Limits

- Benchmarks without pass/fail item outcomes are refused (`non_binary_item_scores`). The perplexity reference is refused by its id (`benchmark_excluded`).
- Only current (`0.1.1`) capability run records are read; older ones are `artifact_not_admissible`.
- The reader trusts the saved item outcomes. It cannot detect a run whose records were edited consistently.
- The reader imports three of the calibration reader's private checks and runs them unchanged: the artifact schema check, the EvalPlus pass-rule check and the sibling `summary.json` check. The two readers do **not** accept the same set of records. This reader is stricter: it also refuses a run that is not scored as a whole, the perplexity reference, repeats, and records without full identity, and it has no "withheld" outcome.
- A `summary.json` in the same directory as a `capability_run` record is always taken to be that record's summary. If some other file of that name sits there, the benchmark is refused, not paired.
- The sibling `summary.json` checks apply to records loaded from a directory. `compare_benchmark` called from Python with plain dictionaries cannot see a sibling file and skips them.
- The output format `infergrade.experimental.paired_compare.v0` has no schema and may change.
