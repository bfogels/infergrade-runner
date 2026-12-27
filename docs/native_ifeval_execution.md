# Packaged native IFEval execution

Local-native IFEval uses `ifeval_native_packaged_v1`; container requests retain the container scorer. No container equivalence or cross-platform pooling is inferred. Other container benchmarks still require Docker. Doctor and direct execution verify the evaluator before downloading or loading the model; missing/stale assets block rather than silently switch scorer.

The verified bundle is independent of host Python packages. A packaging-generated `_native_ifeval_identity.py` in trusted Runner code anchors the complete per-target receipt digest before interpreter/bootstrap execution. Bundle- or job-provided hashes cannot override it. Every inventoried file/link, manifest, source/dataset and English tokenizer pin is checked. An isolated `-I -B` probe verifies Python3.12.13, exact dependency versions/imports,541 fixtures and25/100/541 selection digests. Evaluator subprocesses receive only OS essentials, no credentials or host search paths; Python audit hooks reject networking and child commands. Interruption/timeout terminates and waits for the child. This is pure-text evaluation, not an OS sandbox for executing model code.

Prepare binds scorer-relevant kwargs through a full input-row hash in each task revision. Evaluation verifies the same bundle identity still owns scoring. Protocol fingerprints include receipt/interpreter/scoring-file digests. A dedicated artifact maps exact Google strict and loose outputs, prompt/instruction/response binding and unchanged selected-case denominators. Loose diagnostics do not replace strict scores. Quarantined completed tasks are `not_comparable` with null qualified scores; raw outcomes remain diagnostics.

## Packaging boundary

Desktop preparation and Linux x64 headless packaging rebuild from reviewed archives, materialize internal runtime links and emit the trusted code anchor. Atomic replacement cannot bless a self-rehashed prior bundle. macOS signs embedded evaluator Mach-O files; Windows signs its interpreter; Linux AppImage finalization reseals after linuxdeploy. Explicit platform-matched transforms update runtime/inventory receipts and the code anchor only after the reviewed transform. Source/dataset/tokenizer changes, new/deleted files, unrecorded links or a missing previous trusted anchor fail resealing. Release checksums/signatures cover the final package containing both code anchor and evaluator.

For source validation, explicitly build the evaluator and trusted identity in the isolated checkout, then set `INFERGRADE_NATIVE_IFEVAL_BUNDLE` to that output. This is an operator build path, not a production authentication shortcut. Linux ARM has no reviewed evaluator target and fails closed.

## Validation limits

Offline evaluator checks used synthetic responses on Apple silicon and
emulated Linux x64. The 25-case quarantine check retained null qualified
scores and marked all 25 tasks as incomparable. Linux also produced a
schema-valid 100-case artifact. These checks cover evaluator behavior only.
They cannot establish model performance or native package support.

Build the Linux bundle on a case-sensitive filesystem. Archive entries
can collide when extracted on a case-insensitive volume.
