# MMLU-Pro

Multiple-choice questions in 14 subjects, with up to ten answers each.

| | |
|---|---|
| Panels | `mmlu-pro-compare-200-v1`, `-350-v1`, `-700-v1`, `-1000-v1`: the first questions of one fixed order. `mmlu-pro-28-v1`: 2 for each subject, not among those |
| Tool | Inspect 0.3.298 with inspect-evals 0.30.0 |
| Prepare | `infergrade public-benchmark prepare --harness inspect` |
| Several at once | Yes |

**Grading.** The last line that says `ANSWER:` with a letter counts. Guessing scores about 12%.

**Differs from published scores.** No worked examples are shown. The tool has an option for up to five.

**Watch for**

- The 28 questions test the machinery. They do not compare models.
- A reply that is cut off before its answer line is wrong. Check `hit_token_cap`.
- To compare two files of one model, use 350 questions or more.
