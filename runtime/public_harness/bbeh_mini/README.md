# BBEH mini

Reasoning problems from 23 tasks, the small version of BIG-Bench Extra Hard.

| | |
|---|---|
| Panels | `bbeh-mini-23-v1`, `-46-v1`, `-115-v1`: 1, 2 or 5 for each task. `bbeh-mini-460-v1`: all |
| Tool | Inspect 0.3.298 with inspect-evals 0.30.0. Its scorer is a copy of the authors' code |
| Prepare | `infergrade public-benchmark prepare --harness inspect` |
| Several at once | Yes |

**Grading.** By the tool's rule for each task. Guessing scores about 8%.

**Watch for**

- The published set asks one question in two items with two answer keys. Both are kept.
- Small models often write until the reply limit.
