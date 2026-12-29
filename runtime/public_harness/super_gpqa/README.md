# SuperGPQA

**A diagnostic. Do not use it to compare models.** 26 questions, 2 in each of 13 disciplines.

| | |
|---|---|
| Panel | `super-gpqa-26-v1` |
| Tool | EvalScope 1.16.0 |
| Prepare | `infergrade public-benchmark prepare --harness evalscope` |

**The fault.** The answer reader looks at the last line first and takes one that starts with the word "I" or "A" as that
choice. So a correct `ANSWER: C` followed by "I hope this helps!" is scored as I. In a test with 26 correct replies, adding
that line left 1 correct. Nothing in the report shows it. The tool is not patched, so every report carries weight 0.
