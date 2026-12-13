# Verify a private MMLU-Pro study offline

Use this experimental tool on a finalized local Runner bundle. It checks the MMLU-Pro evidence even if you selected additional benchmarks. It leaves the bundle unchanged.

```bash
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR"
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR" --expected-study-digest "$RETAINED_SHA256"
```

Set `BUNDLE_DIR` to the output directory. For a later comparison, set `RETAINED_SHA256` to the study digest you saved independently when the evidence was trusted. Calculating both digests from the same copy only checks reproducibility.

## Interpret the JSON response

| Disposition | Meaning |
|---|---|
| `internally_consistent` | The study agrees with the supplied bundle and this checkout’s Runner protocol and scorer. |
| `matches_retained_digest` | The study also matches the supplied digest. |
| `refused` | The verifier could not confirm the evidence. Check the `reason` field. |

A successful response includes `study_commitment_sha256`, the scope of the check, counts and limitations. The output omits item text, answer labels, run identifiers and file paths. The script exits with 0 on success, 1 on refusal or 2 for invalid arguments.

An internally consistent bundle can still be fabricated. The digest covers the [study evidence](study_capture.md) and does not establish authorship, verify model bytes, or qualify the study for public comparison. Other benchmarks and unrelated bundle fields fall outside the check.

## What the verifier checks

- The local run completed, passed validation and recorded no simulation. The root summary, manifest, progress and results identify the same bundle.
- The check lists agree and contain exactly one `mmlu_pro_reference_v1` entry.
- Each deployment profile has one completed progress entry, matching result ID and unique manifest path under `results/`. Both native path separators are accepted.
- Each profile reports completed deployment and capability work. It carries the original selection and lists MMLU-Pro as planned, executed and scored. The selection can include other checks outside the capability run.
- Each profile matches the MMLU-Pro study summary, including all failure counts and per-item placement observations. Only the top-level `phase_timings` field is excluded because a resumed run can time scoring again while reusing the original answers.
- The summary, model provenance, artifact resolution when present and all results agree on one full model digest.
- Persisted placement receipts match their embedded copies, including field types.
- The verifier rebuilds the study digest from the recorded cases, predictions, benchmark summary, selection and model identity. It uses the scorer in this checkout at `containers/capability-mmlu-pro/runner.py`.

## Local file handling

Use a stationary copy that no other process is changing. The verifier reads fixed paths and treats bundle content as data. It rejects symbolic links at the selected directory and within it. It leaves parent directories above that boundary unchecked so paths such as macOS `/tmp` work. Files must be regular and at most 64 MiB each.

For both JSON and JSONL, the reader rejects duplicate keys (`json_duplicate_key`), nonfinite numbers (`json_non_finite_number`) and nesting beyond 64 containers (`json_too_deep`). The depth limit applies to every field before decoding, including fields outside the study digest.
