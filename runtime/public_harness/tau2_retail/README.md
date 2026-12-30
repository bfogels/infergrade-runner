# tau2-bench retail

The model is a shop's service agent, with a policy and 15 tools. A second model plays the customer, who wants an order
cancelled, changed, returned or exchanged.

| | |
|---|---|
| Panels | `tau2-retail-12-v1`, `-36-v1`, `-114-v1` (all). Each smaller one is the start of the next |
| Tool | Inspect 0.3.298 with inspect-evals 0.30.0 (`tau2_retail`) |
| Data | `sierra-research/tau2-bench`, MIT, inside the pinned tool |
| Prepare | `infergrade public-benchmark prepare --harness inspect` |
| Context | At least 32,768 tokens for the agent |
| Server | Only a llama-server that Runner starts. One conversation at a time |

The request names the second model:

```json
"customer": {"label": "customer-4b-q4", "path": "/models/customer.gguf", "sha256": "<sha256>", "context_tokens": 16384, "threads": 6}
```

It runs on the processor, so that the model under test has the GPU, with thinking off and greedy sampling.

**Grading.** A conversation passes when the shop's database is right at the end and the agent said the required words. How it
got there does not matter.

**Differs from published scores.** Those use a strong API model as the customer and several tries.

**Watch for**

- **Compare only runs with the same customer model and settings.**
- 7 of the 114 tasks pass when nothing is done.
- A conversation that outgrows the context counts as not passed. The report gives the score if all of them had passed.
- If a server keeps failing on one reply, the run has no score. `--resume` asks that conversation again from the start.
- The grader makes mistakes. An audit of the authors' version ([arXiv 2607.02577](https://arxiv.org/abs/2607.02577))
  disagreed with it on 11 of 112 tasks.
- `scripts/tau2_customer_check.py` helps judge whether a model is fit to play the customer.
