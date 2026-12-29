# SciCode

65 research problems in steps. The model writes a Python function for each step and sees its own earlier ones.

| | |
|---|---|
| Panels | `scicode-6-v1` (23 steps), `scicode-20-v1`, `scicode-59-v1`. The 6 are not among the others |
| Tool | Inspect 0.3.298 with inspect-evals 0.30.0 |
| Prepare | `infergrade public-benchmark prepare --harness inspect --scicode`. 1 GB of test data and a container |
| Needs | Docker with 8 GB of memory, also for `rescore`. 32,768 tokens of context for the 6 problems with 4,096 for a reply |

**The model's code runs only in the container:** no network, no folder of yours, 5 minutes for a step.

**Grading.** The headline is the share of steps passed. The share of whole problems stands beside it.

**What we changed.** Two options of the tool. The container is ours, because the tool's own lacks packages that at least 40 of
the 291 steps need. Earlier thinking is not sent again, because no context would hold it.

**Differs from published scores.** The scientists' background text is included, which makes the problems easier. Scores without
it do not compare.

**Watch for**

- A reply that ends the program early can pass untested, and the stored answers are within the program's reach.
  `infergrade_check` counts steps that look like the first case.
- Few small models solve a whole problem, so read the steps.
- If Runner is killed, a container can stay behind. The next start removes it.
