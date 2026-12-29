# Requests and result bundles

What a run takes, what it writes, and the rules that a program has to follow when it reads the result. The schemas have every
field, and this page says what they cannot. It ships with them in the contract bundle, whose `contract_manifest.json` lists
all files and the version. Start with the schema of a [request](../../schemas/json/run_request.schema.json), a
[manifest](../../schemas/json/manifest.schema.json) and a [result record](../../schemas/json/result_record.schema.json).

## A request

```bash
infergrade run --model Qwen/Qwen2.5-7B-Instruct --backend llama.cpp --tier canary   # simulated, writes a sample bundle
infergrade run --request-file request.yaml --real-run
```

```yaml
spec_version: "0.1-draft"
run:
  model: Qwen/Qwen2.5-7B-Instruct
  quant_artifact: hf://bartowski/Qwen2.5-7B-Instruct-GGUF/qwen2.5-7b-instruct-q4_k_m.gguf
  backend: llama.cpp
  tier: standard
  use_case: general_assistant
  deployment_profiles: [interactive_chat_v1]
```

- `model`, `backend` and `tier` are required. `standard` and `gold` also need `use_case`, or `capability: none`.
- `artifacts.quantized_weights` can pin the file with `uri`, `sha256`, `filename` and `revision`. Runner then fetches and
  checks it.
- `ontology_hints` helps to name the model. It never replaces what the run itself found.
- A field that Runner does not act on is named in a warning, with the right place for it. Nothing is rejected for it.
- `overrides` weakens comparisons with ordinary runs. `overrides.chat_template_id`, `tokenizer_id`, `warmup_runs` and
  `measured_runs` have no effect.
- `upload` works only for a run that the Hub queued.

## A bundle

```text
manifest.json                     status and the list of files. Start here
summary.json, report.md           the outcome, for programs and for people
validation.json, progress.json    whether the bundle is complete, and how to resume it
results/<profile>.json            one result record for each deployment profile
artifacts/environment.json, ontology.json, deployment_metrics.json
artifacts/capability/             scores, and the replies and logs of each check
artifacts/receipts/               the resolved model file and the exact runtime, for a real run
artifacts/runtime-placement/      what llama.cpp said about where the model went
provenance/                       model file, backend settings, hardware, run configuration
```

- A bundle that matches the schema can still describe a failed, partial or simulated run. Check `status` in the manifest and
  `execution` in the record before you compare anything.
- A missing file or field means unknown. Never read it as zero.
- `ontology` in a result record is the authority on what was measured. Other sections may repeat parts of it.
- `verification.local_comparison_grade_candidate` is Runner's proposal. The Hub decides the final `comparison_grade`.
- `benchmark_protocol_identity` has a fingerprint for each scored check. Two results repeat each other only if these are
  equal. Do not conclude it from benchmark names or question counts.
- `runtime_receipt` in a record is short. The full list of runtime files is once in the bundle, in
  `artifacts/receipts/runtime_receipt.json`. A version string alone does not identify a runtime.

## Which model file

- The model's publisher (`model_family.publisher`) and the publisher of the quantized file (`artifact.source`) are two things.
  Do not guess the second from the first, nor from a path.
- Compare `quantization_id`, never the raw label. `Q4KM`, `Q4_K_M` and `q4-k-m` are all `gguf:q4_k_m`. `Q4`, `Q4_0` and
  `Q4_K_M` stay different, and so do `awq:int4`, `gptq:int4` and `safetensors:int4`.
- An unknown label stays unknown. If two sources disagree, `canonicalization_status` is `conflict` and there is no id.
- `artifact_source_id` names provider, repository, publisher and revision, and the SHA-256 names the content. The same bytes
  from two publishers have two source ids. Keep files of unknown publishers apart, not in one group.

## Times of single questions

`item_observations` has one entry for each attempt, failures included, with hashed ids and no text.

- Only the source `request_elapsed` is the time from sending a request to its full reply. Do not mix it with other sources.
  Downloads, loading, waiting and scoring are not in it.
- Pool single entries, not medians, and only within the same questions, revisions and setup.
- Count failed, cut off and recovered requests, and leave them out of a time for finished replies. A recovered request has
  the time of its last attempt only.
- `item_observations_complete: false` means that entries are missing. The most that a result holds is 10,000.

## Where the model was placed

Each start of llama.cpp has a receipt with what was asked for and what its log showed. An entry above names its receipt by
`placement_invocation_id` and `placement_fingerprint`.

- Never fill an unknown observation from the request, or from another receipt.
- A device holds weights only if its model buffer is larger than zero. Being listed or named does not show it.
- All layers offloaded does not mean that no main memory or processor was used. Buffer sizes are what llama.cpp allocated, not
  measured memory.
- Keep different contexts and fingerprints apart when you compare speed.
- `runtime_placement_receipts_complete` says that no receipt was cut or contradicted. It does not say that every entry has
  one. A result holds at most 128.
- A fingerprint binds content. It does not prove which hardware ran.

## NVIDIA cards

- `overrides.cuda_device_uuids` names physical cards by full UUID. UUIDs stay on the machine. Results have only the logical
  layout, `configuration.cuda_device_layout`: number of cards, split mode and weights. Weights are what was asked for.
- A paired machine offers its choices as `infergrade.cuda_job_choices.v1`. A job that uses one sends all three fields:
  `native_device_policy_revision` (null if no preference was saved), `native_device_inventory_revision` and the complete
  `native_device_choice` as it was offered. Runner refuses a partial, changed or outdated choice.
- The schema cannot check that revision ids are unique and that references point to an offered choice. A reader has to.
- No choice means Runner's default, not one card and not all.

## Servers that Runner did not start

`observed_runtime_v1` and `observed_quick_suite_v1` describe a server that somebody else started. Its model name is what it
says of itself. File, publisher, quantization and build stay null, and the result can never be promoted, compared or
recommended.
