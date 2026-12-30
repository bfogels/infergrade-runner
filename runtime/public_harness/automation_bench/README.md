# AutomationBench

Jobs in sales, marketing, operations, support, finance and HR, done by calling the APIs of simulated apps. The model has three
tools and 50 replies, and code checks the state that it leaves.

| | |
|---|---|
| Panels | `automation-bench-12-v1`, `-30-v1`, `-102-v1`: 2, 5 or 17 for each field |
| Tool | EvalScope 1.16.0 with `zapier/AutomationBench` 1.0.5 at a fixed commit, MIT |
| Prepare | `infergrade public-benchmark prepare --harness automation`. Needs Python 3.13 and a C++ compiler |
| Context | At least 32,768 tokens, and better as much as you can give |
| Server | Only a llama-server that Runner starts. One task at a time |

**Grading.** `pass_rate` is the share of tasks in which every check holds. `partial_credit` is the average share of checks that
hold, and has more room.

**Differs from published scores.** This is the public task set. The published ones come from private tasks.

**Watch for**

- Strict passes are rare, and a small model may pass none.
- Tool results stay in the conversation. A task that outgrows the context is graded on what it had reached.
- Nothing leaves the machine: a URL is matched to a simulated app.
