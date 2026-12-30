# OpenAI MRCR

A long chat holds 2, 4 or 8 similar requests, such as "write a poem about tapirs". The model has to repeat the answer to one of
them, with a code in front.

| | |
|---|---|
| Panels | `mrcr-{2,4,8}needle-{8k,16k,32k,64k,128k}-v1`: every item of one length, 94 to 106. `mrcr-8needle-32k-24-v1` and `mrcr-2needle-12-v1` for a quick look |
| Tool | EvalScope 1.16.0 |
| Data | `openai/mrcr` at a fixed revision, MIT. 191 to 272 MB for each panel |
| Prepare | `infergrade public-benchmark prepare --harness evalscope --panel mrcr-8needle-32k-v1` |
| Several at once | No |

**Grading.** The similarity of the reply to the right answer, from 0 to 1, or 0 without the code. The report gives a mean, not a
count. With 8 needles, repeating any of the answers scores about 19%.

**Watch for**

- Runner refuses a context that is too small before it asks anything.
- A reply that is cut off still earns a part of the score.
- Some chat templates refuse two user messages in a row, such as those of Gemma 2 and some Mistral models. Such a model cannot
  be asked. That is not a score of 0.
- EvalScope ignores blank space before the code, and OpenAI's function does not. `scripts/mrcr_upstream.py regrade` grades a
  finished run with OpenAI's own.

**Not the same:** Google DeepMind's "MRCR v2" has other conversations and another scorer. OpenAI corrected its data on
5 December 2025, so older scores do not compare.
