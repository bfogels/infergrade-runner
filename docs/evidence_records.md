# Evidence records written without a run (experimental)

The Hub writes two records from published information alone. Runner owns their vocabulary and rules in
`infergrade.evidence_records`, and the examples in `python/runner-core/tests/evidence_records_v1.examples.json`.

The Hub uses a byte-for-byte copy of both files. Each repository's tests hold the same two digests, so a change must be
made in both together. The rule file uses the standard library only, so the copy runs unchanged. The Hub adds checks
of its own, such as which address a publisher may speak from.

This is not part of the Runner contract version, and the records are not in `schemas/`. They are experimental, and a
JSON schema could not state rules such as "a summary must follow from its facts".

## Where a datum came from

| Class | Meaning |
|---|---|
| `observed` | Fresh inference on an identified setup. In these two records: only a test in which an engine build read a file's metadata |
| `replayed` | A recording of observed evidence, served again |
| `estimated` | Computed from a model, such as a memory formula |
| `simulated` | Made-up fixtures, for tests |
| `externally_reported` | Published by a maker or a third party |

The class says where a datum came from, not whether it can be trusted. A record's own claim about its class proves
nothing.

## How far the knowledge goes

`discovered`, `inspected`, `parsed`, `loaded`, `executed`, `benchmarked`, `qualified`. Published metadata can reach
the first three.

## Readiness report

`infergrade.experimental.model_readiness.v1`: what is published about running a model.

- Every fact names its level, its class and a source with an address and a retrieval time.
- A fact's class is `externally_reported` or `estimated`. There is one exception: a test in which a named engine build
  read a named file's metadata is `observed`. Such a fact has a fixed set of keys, with the digests of the engine tool
  and of the file, and no room for anything else. It is `parsed` if the build read the file, and `inspected` if it
  refused. `parsed` does not mean that the model loads.
- A tested fact must sit under `engine_support`. Its file digest must be the digest that the report lists for the one
  file whose metadata it shows, so a report without that file cannot hold a tested fact. One engine build on one
  platform may have one finding for a file.
- An evidence class outside a fact is refused.
- **Only listed keys are allowed.** A report has no key for a score, a speed or a recommendation, and a new key must
  be added here first. The only fit it holds is an estimate's word for each machine, such as `within_estimate`. Values under `state`, `status` and `finding` must come from a fixed list. Other text, such
  as file names, is not checked.
- The summary must equal the highest level among the facts, with the fixed sentence for that level.

## External observation

`infergrade.experimental.external_observation.v1`: one published number with its source, retrieval time and recorded
conditions.

- Its class is always `externally_reported`.
- It has a fixed set of fields, each a number or a short name. A sentence does not fit.
- It lists the conditions that were not recorded. The source may still state them.
- Its identifier covers every stated field, so an edit is noticed. It is not a signature.

Neither record can stand in for a run: `usable_as_observed` is false for both, whatever they say about themselves.
