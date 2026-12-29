# LiveCodeBench

Contest problems from AtCoder and LeetCode. The model writes one Python program for each, and hidden tests decide.

| | |
|---|---|
| Panels | `livecodebench-v6-30-v1`, `-90-v1`, `-168-v1`. Each smaller one is the start of the next |
| Tool | EvalScope 1.16.0 (`live_code_bench`) |
| Data | Release 6: 175 problems from January to April 2025, 124 MB |
| Prepare | `infergrade public-benchmark prepare --harness evalscope --panel livecodebench-v6-30-v1` |
| Request | Needs `"model_code": "runs_in_a_sandbox"` |
| Several at once | Yes. The programs are then tested one at a time |

**The programs run only [in a sandbox](../../docs/sandbox.md).** macOS and some Linux systems have one. Elsewhere add
`--livecodebench` to `prepare`, which builds a container with Docker.

**Grading.** The program is what stands between the last two lines with three backticks. Every test has to pass, and each may
take 6 seconds. The score is the share of problems solved with one try.

**We leave out 7 problems** whose statements accept answers that the grader does not.

**Watch for**

- **Do not rest a decision on these grades alone.** The tool runs a program inside the process that holds the expected outputs, so
  a program could in principle pass its problem without solving it, and no independent regrade has checked the grades. Every
  report says so in `grade_integrity`.
- A right but slow program can fail on a busy machine. `programs_out_of_time` counts them.
- If the server leaves thinking inside the answer, code in it can be taken for the program.
- A program that reads its input with `open(0)` fails.
- On macOS, a program that leaves a process running gets no grade.

**Differs from published scores.** Model cards say "LiveCodeBench v6" without naming the problems they asked.
