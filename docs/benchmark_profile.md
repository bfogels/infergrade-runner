# Experimental established-benchmark profile

Status: experimental, read-only, offline. Not a contract, schema, bundle field,
Hub surface or recommendation input.

```bash
PYTHONPATH=python/runner-core/src python3 -m infergrade.benchmark_profile RESULT_JSON
PYTHONPATH=python/runner-core/src python3 -m infergrade.benchmark_profile RESULT_JSON --format json
```

It reads one saved result-record JSON, plus the Runner's own capability catalog
for display allowlists only, and prints two separate sections:

1. **Established benchmark observations** for IFEval, MMLU-Pro reference,
   EvalPlus HumanEval+ and EvalPlus MBPP+: name, scope, tier, evidence lane,
   state, the saved primary score, success/observation counts, case and failure
   counts, the saved 95% Wilson interval when both bounds match Runner at six decimals, protocol facts and
   caveats.
2. **Historical local composite**: the saved `capability_score` and component
   weights, copied unchanged, with label, method, version, state and component
   ids shown only when recognized.

Other benchmark ids in the result are listed under `not_profiled_check_ids`
when the catalog knows them; any other id is listed once as `unrecognized`.

## States

- `observed`: every check below passed; the saved score and counts are shown.
- `unavailable`: the benchmark is in the result but at least one field is
  missing, incomplete or contradictory. No score, success count or interval is
  shown. `reason_codes` explains why.
- `not_in_result`: the benchmark was not run or not recorded.

## What makes a check unavailable

- The run is not an explicit real local run (`execution.simulated` is not
  `false`) or is a demo fixture; the tier is not recorded; or
  `capability_run_count` is not 1.
- Status is not `completed`, or any unscored generation failure is recorded.
- Primary metric missing, renamed (for example, loose IFEval accuracy) or out
  of range.
- Success/total counts missing or not matching the score to six decimals; the
  denominator not equal to every selected case; failure accounting inconsistent.
- Output-shape gate missing or not `passed` (IFEval, MMLU-Pro reference). A
  saved EvalPlus gate must also be `passed`.
- Per-check or aggregate protocol identity fails
  `protocol_identity.validate_capability_protocol_identity`.
- Scorer policy missing or unsupported. MMLU-Pro reference requires
  `exact_multiple_choice_letter_accuracy_v4`; EvalPlus requires
  `evalplus_pass_at_1_plus_conjunction_v3` (legacy v2 is refused); IFEval
  accepts the container scorer or `ifeval_native_packaged_v1` with its recorded
  evaluator identity.
- EvalPlus dataset, revision, base-versus-plus pass rates, failed count,
  selection policy or completion normalization contradict the counts.
- Registry metric, selection metric, saved component score, coverage list or
  saved interval contradict the benchmark result.
- `case_results`, when saved and not null, is not a list of objects
  (`case_results_malformed`); has a row count different from the scored
  `total_count` (`case_results_count_mismatch`); has a missing, non-string or
  duplicate row id, keyed by `task_id` then `case_id` as the Runner joins rows
  (`case_results_id_invalid`); or, for MMLU-Pro reference, has a `correct`
  flag that is missing or not boolean, or a count of `true` flags different from
  `correct_count` (`case_results_correctness_mismatch`). Rows are counted, not
  re-graded: expected and predicted answers are never read, so a malformed
  answer the scorer marked wrong remains a valid row.

## Input refusals

Exit status 2 with one fixed-text line on stderr, for text and JSON output
alike, when the input:

- cannot be read, is over 64 MiB, is not UTF-8 or is not valid JSON;
- repeats a key inside any JSON object;
- has an integer outside the signed 64-bit range, a float that overflows, or
  `NaN`/`Infinity`;
- nests objects or arrays more than 64 levels deep;
- is not a JSON object or not a result record.

The message never echoes the path, a key or a value, and no traceback is
printed.

## Exact limitations

- Every observation is a local run with the setup's runtime, quantization,
  chat template and generation policy. It is not lab-equivalent and not
  automatically comparable to published scores or to other results.
- MMLU-Pro reference is a local adaptation (direct option letter, short answer
  budget, exact letter match), not the published chain-of-thought protocol.
- IFEval shows prompt-level strict accuracy only. Loose and instruction-level
  metrics are not substitutes and are not shown.
- EvalPlus pass@1 requires both base and plus tests on one recorded completion
  after local completion normalization.
- Saved results record the selected item count, not the upstream dataset size.
  The profile never claims full-dataset coverage.
- Model-output failures that the Runner scored as wrong stay observed with a
  caveat. Any unscored generation failure makes the check unavailable.
- It does not re-score, re-run, download, or open artifact paths named in the
  result. It cannot detect errors that are consistent across all saved fields.
- Per-case checks cover only row count, row ids and MMLU-Pro `correct` flags.
  EvalPlus `passed` flags and IFEval per-instruction results are not
  cross-checked. Results with absent or null `case_results` are not penalized. These are
  consistency checks against the Runner's own scorer, not protocol parity.
- No new aggregate, rank, winner, cross-result comparison or headline from
  diagnostic components is produced. The historical composite is copied, not
  recomputed, and is not an established benchmark score.
- Output never includes prompts, responses, case ids, answers, label
  distributions, hashes, bundle or result ids, model or file names, paths or
  runner labels. Every string is fixed text or is allowlisted against Runner
  constants (result spec version, current registry version, score roles,
  capability states and statuses) or the Runner capability catalog (check ids,
  evidence lanes, surface score labels, versions and methods, and each
  supported check's answer constraint). Any other value is shown as
  `unrecognized`. That includes registry versions, score labels and ids from
  older or newer Runner releases. If the catalog cannot be read, catalog-derived
  values are shown as `unrecognized` too; states do not change. Numbers are
  copied as saved.
