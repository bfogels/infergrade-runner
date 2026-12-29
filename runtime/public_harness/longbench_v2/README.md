# LongBench v2 documents

Does a setup still answer right at the context, number of questions at once and prompt caching that you chose for speed? Each
question has four answers and is about a whole document. **It is no test of retrieval:** nothing is searched.

| | |
|---|---|
| Panels | `longbench-v2-docs-24-v1`, `longbench-v2-docs-88-v1`. The 24 are part of the 88 |
| Tool | EvalScope 1.16.0 |
| Data | `zai-org/LongBench-v2`, Apache-2.0, 466 MB. The questions about documents that have under 28,672 tokens |
| Prepare | `infergrade public-benchmark prepare --harness evalscope --data longbench_v2` |
| Request | `concurrency` (1 to 8) and `prompt_cache` (true or false). `context_tokens` is for each question at once: 32,768 |

## Check a load

Run one setup alone (`concurrency` 1, `prompt_cache` false), once more alone, and once loaded. Regrade each run. Then:

```bash
infergrade public-benchmark check-load --alone runs/alone --loaded runs/loaded --margin 0.10
```

Choose settings with the 24 questions and confirm with the other 64, which the command keeps apart. Comparing the two runs
alone shows how much changes when nothing was changed.

**64 questions see only large losses:**

| Gained | Lost | Loss still possible |
|---|---|---|
| 0 | 0 | 5.7 points |
| 1 | 1 | 7.0 points |
| 2 | 2 | 8.1 points |
| 4 | 4 | 9.9 points |
| 0 | 1 | 8.3 points |
| 0 | 2 | 10.7 points |

**Watch for**

- Always naming the same letter passes 21 of the 64. A model needs 29 of the 64 to be clearly better.
- `answers_not_read` counts replies without a last line `ANSWER: C`. If it is high, the score is about format.
- Each document is asked about once, so "no loss" says almost nothing about caching.
- With two cards, llama.cpp may split the model differently each time. Free both cards before each run.
