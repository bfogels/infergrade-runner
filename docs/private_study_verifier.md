# Verify a private MMLU-Pro study offline

Use this experimental tool on a finalized local Runner bundle. It checks the MMLU-Pro evidence even if you selected additional benchmarks. It leaves the bundle unchanged.

```bash
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR"
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR" --expected-study-digest "$RETAINED_SHA256"
```

Set `BUNDLE_DIR` to the output directory. For a later comparison, set `RETAINED_SHA256` to the study digest you saved independently when the evidence was trusted. Calculating both digests from the same copy only checks reproducibility.

## Commitment versions

Version 1 remains the default. Its digest is unchanged. To include the runtime evidence, select version 2
both when recording the study digest and when checking it later.

```bash
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR" --commitment-version 2
python3 scripts/verify_private_study.py --bundle "$BUNDLE_DIR" --commitment-version 2 --expected-study-digest "$RETAINED_SHA256"
```

Keep the version with the retained digest. Only versions 1 and 2 are supported. The two versions produce
different digests. The library refuses cross-version checks with `commitment_version_mismatch`.

### What version 2 checks

**Native runs** require `local_native` on every profile. The manifest must declare a runtime receipt that
passes the upload checks, including successful verification before launch and after the run. Every result
must contain the matching compact receipt with the same field types. The lock summary in `progress.json`
must agree. The sorted role list must include `cli` and `server` and may also include `perplexity`.
A missing required role or a noncanonical order can cause `runtime_roles_incomplete`.
Each role must appear on exactly one file. Several roles may share a file. Two files claiming the same
role cause `runtime_role_holder_invalid`. The role file list must match the manifest entries, including
field types. The progress lock must use the expected lock version and agree with the receipt's maturity.

The verifier recomputes the lock ID from the bundle ID, build ID and roles. Current IDs also bind the
file path and digest for each role. A legacy ID cannot establish which file held each role when the lock
was created. Both forms can return `runtime_binding_state` of `bound`. The checks can also fail with
`runtime_receipt_artifact_missing`, `runtime_receipt_invalid`, `runtime_receipt_mismatch`,
`runtime_lock_mismatch` or `runtime_lock_not_owned`.

**Container runs** require `local_container` on every profile. The report gives `runtime_binding_state`
of `not_bound`. Runner omits the receipt and lock keys for these runs. Any value in those fields,
including `false`, `0`, `[]`, `{}` or `null`, causes `runtime_receipt_unexpected`.
Mixed execution modes cause `execution_mode_inconsistent`.

When calling `study_capture` directly, pass only a binding returned by
`infergrade.study_runtime.runtime_binding` for the same bundle. Anything other than its two exact shapes is
refused (`runtime_binding_invalid`). The caller remains responsible for reading the bundle safely and for
retaining the original digest independently.

The binding covers the bundle's runtime evidence only. It does not prove the binaries were unchanged for each
request, that the private lock file still exists, or which template was used.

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
