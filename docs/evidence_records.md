# Evidence records written without a run (experimental)

The Hub writes two records from published information alone. Runner owns their vocabulary and core rules in
`infergrade.evidence_records`, and the examples in `python/runner-core/tests/evidence_records_v1.examples.json`. The
Hub keeps an identical copy of that file, and both test suites check every example. This is not part of the Runner
contract version yet.

## Where a datum came from

| Class | Meaning |
|---|---|
| `observed` | Fresh inference on an identified setup |
| `replayed` | A recording of observed evidence, served again |
| `estimated` | Computed from a model, such as a memory formula |
| `simulated` | Made-up fixtures, for tests |
| `externally_reported` | Published by a maker or a third party |

The class says where a datum came from, not whether it can be trusted. A record's own claim about its class proves
nothing.

## How far the knowledge goes

`discovered`, `inspected`, `parsed`, `loaded`, `executed`, `benchmarked`, `qualified`. Published metadata can reach
the first three. `parsed` needs a named engine build that was tested on the file's metadata. It never means that the
model loads.

## The two records

- **Readiness report** (`infergrade.experimental.model_readiness.v1`): what is published about running a model. Every
  fact names its level, its class (`externally_reported` or `estimated`) and a dated source. Words such as "loadable"
  or "supported" are refused.
- **External observation** (`infergrade.experimental.external_observation.v1`): one published number with its source,
  retrieval time and recorded conditions. Its class is always `externally_reported`. It has no field for text, and it
  lists the conditions that were not recorded.

Neither can stand in for a run: `usable_as_observed` is false for both, whatever they say about themselves.
