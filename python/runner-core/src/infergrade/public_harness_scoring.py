"""A scoring version for each benchmark of the public benchmark lane, kept by hand.

Results of several runs of one setup are pooled only if they were asked, produced and graded the same way. The digest of the
lane's code (`lane_sha256`) says which code exactly made a run, and changes with every fix, so pools keyed on it would never
grow. The version here changes only when somebody raises it.

**Raise a benchmark's version with any change that could alter one of its questions, one of its grades, or how a reply to
it is produced.** For example: another harness version, dataset or scorer pin; another prompt, option or environment
setting handed to the harness; a change to what is sent with a request (sampler fields, the thinking switch, the reply
limit's name); a change to which replies count as answered, cut off or without a grade; a change to how a score is added
up from grades. A change that only reads, checks, reports or refuses more leaves it alone. When unsure, raise it. Change the
line's words with the number, so that the file says what the current version covers. A benchmark that the lane learns gets
version 1, and a test fails while it has none.

What a version does not cover, because a run's identity names it separately: the model, the sampler and seed, the reply
limit, escalating reply limits, whether tau2's agent gets its earlier thinking back, the context, the server's build, and the panel's questions.
"""
from __future__ import annotations

from typing import Dict, Tuple

# benchmark, by the lane's name for it: (version, what that version covers)
VERSIONS: Dict[str, Tuple[int, str]] = {
    "ifbench": (1, "EvalScope 1.16.0; loose and strict prompt-level grades; a few items without a grade count as not right"),
    "super_gpqa": (1, "EvalScope 1.16.0 and its own answer reader; a diagnostic with weight 0"),
    "openai_mrcr": (1, "EvalScope 1.16.0; the mean of its match score from 0 to 1, a cut-off reply included"),
    "longbench_v2": (1, "EvalScope 1.16.0; whole documents, the load named in the request"),
    "live_code_bench": (1, "EvalScope 1.16.0; release 6 problems; a program is tested in a sandbox of its own or on the machine, as the request says"),
    "mmlu_pro": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; no worked examples; the last ANSWER line counts"),
    "bbeh_mini": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; both items of a question asked twice are kept"),
    "gpqa_diamond": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; asked once each; answers in the harness's fixed order (seed 42)"),
    "bfcl_single_turn": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; one request with tools, graded by the harness's checker"),
    "bfcl_multi_turn": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; turn limit 50; a diagnostic with weight 0"),
    "scicode": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; background on; earlier thinking not sent again; Runner's own test container"),
    "tau2_retail": (1, "Inspect 0.3.298 with inspect-evals 0.30.0; a second model plays the customer and is named in the run's identity"),
    "automation_bench": (1, "EvalScope 1.16.0 in its own environment; the harness's own shuffle and tasks for each domain"),
}


def version(benchmark: str) -> int:
    """The scoring version of one benchmark. A benchmark without one cannot be run: its results could never be pooled safely."""
    if benchmark not in VERSIONS:
        from infergrade.public_harness import HarnessError  # here, because that module builds on this one
        raise HarnessError("%s has no scoring version; give it one in public_harness_scoring.py (a new benchmark starts at 1)" % benchmark)
    return VERSIONS[benchmark][0]


def covers(benchmark: str) -> str:
    """In one line, what the current version of a benchmark covers."""
    version(benchmark)
    return VERSIONS[benchmark][1]
