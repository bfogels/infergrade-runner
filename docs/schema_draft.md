# Execution schema reference

The published contract retains this filename for compatibility. Use
`schemas/contract_manifest.json` to identify the contract version and
the files shipped together. The JSON schemas define validation rules.

| Data | Schema under `schemas/json/` | What to check |
| --- | --- | --- |
| Run request | `run_request.schema.json` | The request specifies `spec_version` and `run`. |
| Run configuration | `run_config.schema.json` | Match the configuration ID and its embedded request. |
| Bundle manifest | `manifest.schema.json` | Check the bundle and result versions, status and file inventory. |
| Result record | `result_record.schema.json` | Match the bundle ID and inspect execution, verification and provenance. |
| Runtime | `runtime_selector.schema.json` and `runtime_receipt.schema.json` | Distinguish the requested runtime from the recorded execution. |

Start with `schemas/examples/run_config.tinyllama_preview_demo.json` to
inspect a configuration. Use the [input and output guide](input_output_spec.md)
for artifact layout and [contract ownership](contract_ownership.md) for
versioning. A schema-valid record can describe an unsuccessful run. Check
execution status and evidence eligibility before comparing results.
