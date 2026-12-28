# Third-Party Code

This directory holds small vendored benchmark assets that improve reproducibility for InferGrade container builds.

## Included

- `instruction_following_eval/`
  - Source: Google Research `instruction_following_eval`
  - License: Apache-2.0 (upstream `LICENSE` is vendored in the subtree)
  - Purpose: official IFEval benchmark logic and input data for the first InferGrade instruction-following capability container
  - Retrieved from commit `fa55fe4af97c6756b6fe5b0639464f6b72f37c5a`
- `ifeval_prompts/`
  - Source: Google Research `instruction_following_eval`, commit `ceea2f13fd823c3493d6e6f232f334d083671c94`
  - License: CC BY 4.0, as the upstream repository says of all its datasets
  - Purpose: IFEval's prompts, so that packaging does not download them
- `ifbench/`
  - Source: Ai2 `allenai/IFBench`, commit `36e538d6c7fd293a810c662db36f2e359f87855d`
  - License: Apache-2.0 for the code (upstream `LICENSE` is vendored); the prompts are the IFBench test data by Ai2 (allenai/IFBench_test), made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/), and are fetched by digest while packaging
  - Purpose: unmodified official IFBench scorer
- `ifstruct/`
  - Source: Liquid AI `Liquid4All/ifstruct`, commit `73e03a6d3a8508357ba430675a106d4887abedf3`
  - License: Apache-2.0 (upstream `LICENSE` is vendored); the prompts are fetched by digest while packaging
  - Purpose: unmodified official IFStruct validator. Upstream's API client and command line are not included

Neither project may be installed by package name; see [docs/public_instruction_benchmarks.md](../docs/public_instruction_benchmarks.md).

The code in these directories remains subject to the upstream project licenses and notices. See [docs/third_party_license_audit.md](../docs/third_party_license_audit.md) for the audit trail.
