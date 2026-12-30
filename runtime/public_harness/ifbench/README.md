# IFBench

Precise, unusual instructions that code can verify.

| | |
|---|---|
| Panels | `ifbench-30-v1`, `ifbench-300-v1` (all). `ifbench-100-v1` is a draw of its own |
| Tool | EvalScope 1.16.0. `rescore` also runs the authors' own scorer at a pinned commit |
| Data | `allenai/IFBench_test` by Ai2, [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/) |
| Prepare | `infergrade public-benchmark prepare --harness evalscope` |
| Several at once | Yes |

**Grading.** There is a strict and a loose score. Runner puts the loose one first and EvalScope the strict one. The report has
both.

**Differs from published scores.** The authors run at temperature 0.

**Watch for**

- A thinking model can use its whole reply limit. Check `hit_token_cap`.
- The standard check `ifbench_v1` is another measurement: there Runner writes the replies, with thinking off.

Paper: [Generalizing Verifiable Instruction Following](https://arxiv.org/abs/2507.02833). Do not install `ifbench` from PyPI:
the name is not the authors'.
