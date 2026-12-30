# GPQA Diamond

198 four-choice questions in biology, chemistry and physics, written and checked by experts.

| | |
|---|---|
| Panels | `gpqa-diamond-50-v1`, `-100-v1`, `-198-v1`. Each smaller one is the start of the next |
| Tool | Inspect 0.3.298 with inspect-evals 0.30.0 |
| Data | The authors' own archive at a fixed commit, 2.3 MB, without an account. CC BY 4.0 |
| Prepare | `infergrade public-benchmark prepare --panel gpqa-diamond-198-v1` |
| Several at once | Yes |

**Grading.** The last line that says `ANSWER:` with a letter counts. Guessing scores 25%.

**Differs from published scores.** Each question is asked once. The tool's own default is four times with an average.

**Watch for**

- A reply that is cut off before its answer line is wrong. Check `hit_token_cap`.
- A right answer in another form, such as in bold or in a box, is not read.
- The authors ask that the questions are not shown in plain text online. Keep a run's `private/` folder off the web.
