# Reading benchmark coverage

The filename is retained for existing contract consumers. In
`schemas/capability_catalog.json`, use `coverage_expansion_priorities` to
identify gaps in the evidence. Each entry describes a hardware class,
model, target quantizations, use case and benchmark checks. Its `rank`
orders coverage priorities. It says nothing about how a model performed.

For a particular result, match the model, quantization, hardware and
benchmark protocol to the question being asked. Check the run status
and actual coverage before making a comparison.

- A planned check is not evidence that a harness ran.
- A catalog estimate is not an observed duration or throughput.
- A hardware target does not establish installation or execution support.
- Quantization fidelity comparisons require matching model lineage and
  protocol. They cannot rank quality across model families.

See [local benchmark methodology](local_benchmark_methodology.md) for the
limits on claims supported by local runs.
