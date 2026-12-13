# Checking a private MMLU-Pro study

Use `infergrade.study_capture` when you need to tell whether a later analysis used
the same cases, predictions and scoring evidence you checked originally. This
experimental library runs locally. It does not start inference, upload data,
save a receipt or change the Runner bundle format.

## Inputs

Use a completed `mmlu_pro_reference_v1` run and the matching Runner checkout.
Keep raw cases, answers and identifiers private.

| Argument | Source |
|---|---|
| `artifact_sha256` | Full lowercase SHA-256 of the model file, supplied by the caller |
| `summary` | Enriched benchmark summary returned by `execute_capability_suite` in `benchmark_results[benchmark_id]` |
| `predictions` | Ordered rows from the benchmark's `predictions.jsonl` |
| `cases` | Ordered rows from its `cases.jsonl` |
| `selection_check` | The unique entry for this benchmark in the run's `benchmark_selection.benchmark_checks` |
| `prediction_letter` | The matching scorer's `_prediction_letter` from a trusted copy of `containers/capability-mmlu-pro/runner.py` |

Use trusted code for the scorer. Never execute scripts supplied inside a bundle.
When reading a saved run, check the artifact digest against the original file
and the bundle's provenance. The library receives only the digest.

## Checking a study again

At the original review, retain the returned commitment separately from the
evidence. Later, supply that saved commitment and the evidence under review.

```python
from infergrade.study_capture import build_study_commitment, verify_study_commitment

original = build_study_commitment(
    artifact_sha256, summary, predictions, cases, selection_check, prediction_letter
)
# In a later analysis, load the independently retained original.
verify_study_commitment(
    original, artifact_sha256, summary, predictions, cases, selection_check, prediction_letter
)
```

Runner derives the benchmark protocol from the supplied inputs. Every generation
must have completed, match the corresponding case revision and carry a valid
placement receipt. The library checks the scorer's per-case outcomes and totals,
including category accuracy. An unparseable completed answer counts as incorrect.
A failed generation prevents the study from being committed.

Runner also rebuilds the task performance summary from the prediction rows.
This checks that each reported observation points to the correct invocation,
even when two invocations have identical placement fingerprints. The summary
can omit receipts at its size limit. The commitment still covers every row.

The commitment contains digests, counts and a scope statement. It binds the
ordered rows and their invocation membership without returning raw answers,
invocation IDs or scorer labels. A `StudyCommitmentError` includes a `reason`
for the first failed check.

## Limits

Without an independently retained commitment, the check establishes internal
consistency only. A fabricated but self-consistent set of inputs could pass.
The caller supplies the model identity and the answer parser. The check cannot
establish the effective template, runtime build, backend or eligibility for
comparison. Keep these records out of public recommendations.
