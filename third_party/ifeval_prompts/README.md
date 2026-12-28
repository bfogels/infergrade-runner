# IFEval's prompts

`input_data.jsonl` is the unmodified input data of Google Research's
[`instruction_following_eval`](https://github.com/google-research/google-research/tree/ceea2f13fd823c3493d6e6f232f334d083671c94/instruction_following_eval),
541 prompts, from commit `ceea2f13fd823c3493d6e6f232f334d083671c94`.
SHA-256 `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`, 207,111 bytes.

By Google Research, from "Instruction-Following Evaluation for Large Language Models" (Zhou et al., arXiv 2311.07911).
The upstream README says: "All datasets in this repository are released under the CC BY 4.0 International license",
<https://creativecommons.org/licenses/by/4.0/legalcode>. The scorer's code beside it is Apache-2.0.

`scripts/prepare_native_ifeval_bundle.py` reads the file here and checks its SHA-256, so packaging does not download it.
It has a folder of its own because the scorer's folder is copied into the IFEval container, whose identity is a digest of its inputs.
