# BFCL

The Berkeley Function-Calling Leaderboard, in two parts.

| | Single-turn | Multi-turn |
|---|---|---|
| Asks | One request with tools on offer: call the right one, or none | Whole conversations with simulated tools |
| Panels | `bfcl-single-turn-40-v1`, `-120-v1`, `-360-v1`: up to 4, 12 or 40 in each of 10 categories | `bfcl-multi-turn-40-v1`: 10 in each of 4 categories |
| Context | At least 16,384 tokens | At least 32,768 tokens |
| Counts as | A measurement | **A diagnostic with weight 0** |

Tool: Inspect 0.3.298 with inspect-evals 0.30.0. Data: `ShishirPatil/gorilla` at a fixed commit, Apache-2.0. Prepare with
`infergrade public-benchmark prepare --harness inspect`. One item at a time.

**Grading.** By the benchmark's own checker. Tool arguments are read as data and never run.

**We leave out** items in which the checker rejects the benchmark's own answer, and requests that appear twice: 58 of 3,475 for
single-turn. For multi-turn we also leave out conversations that cannot be graded when cut short, so none is look-up only.

**Watch for**

- **Multi-turn's checker can fail a good conversation.** `python3 -m infergrade.bfcl_audit` draws failed conversations for
  people to review and estimates how often it is wrong.
- Single-turn scores of small and large models lie close together.
- In a conversation, thinking is sent back to the model. Start your own server with its reasoning parser on.
- Multi-turn is slow: each reply reads the whole conversation again.
