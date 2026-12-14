"""Shared synthetic bundle producer for the calibration reader tests (test-only, no evaluator change).

Runs the real ``execute_capability_suite`` writer with case preparation and container evaluation
mocked, so tests get genuine writer-produced EvalPlus bundles without any image, model or network.

Writer facts this relies on (c5e01457 and later): the EvalPlus artifact takes ``scoring_policy``
from the evaluator summary. Summaries here are synthetic container outputs:
- V2 rows follow the v2 container's shape (``evalplus_pass_at_1_normalized_v2``, the only policy
  the c5e01457 container writes);
- V3 rows are **synthetic** v3-shaped summaries (``evalplus_pass_at_1_plus_conjunction_v3``); no v3
  container exists at c5e01457, so V3 bundles model a newer evaluator image, not shipped behaviour;
- MISSING omits ``scoring_policy``: how the c5e01457 writer then labels the artifact is the writer's
  own behaviour (it falls back to v2), which tests may assert explicitly;
- FAIL makes the evaluator raise, so the writer's own failure path writes a failed summary.
"""

import json
import os
import shutil
import tempfile
from unittest import mock

from infergrade import capabilities
from infergrade.capabilities import execute_capability_suite
from infergrade.models import RunRequest

V2 = "evalplus_pass_at_1_normalized_v2"
V3 = "evalplus_pass_at_1_plus_conjunction_v3"
MISSING = object()
FAIL = object()


class _Adapter(object):
    def generate_text(self, request, prompt, max_tokens):
        return {"text": "    return 1", "status": "completed", "error": None}


def _cases(benchmark_id):
    prefix = "HumanEval" if benchmark_id == "evalplus_humaneval" else "Mbpp"
    return [{"case_id": "%s/%d" % (prefix, i), "task_id": "%s/%d" % (prefix, i),
             "prompt": "def f%d():\n" % i, "entry_point": "f%d" % i} for i in range(2)]


def _prepare(spec, benchmark_dir, tier):
    with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
        for case in _cases(spec.benchmark_id):
            handle.write(json.dumps(case) + "\n")
    with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({"benchmark_id": spec.benchmark_id, "dataset": spec.benchmark_id.split("_", 1)[1],
                   "case_count": 2, "evalplus_revision": "synthetic-revision",
                   "sample_policy": "synthetic_first_2"}, handle)


def evaluator(policies):
    """Synthetic container evaluation: one passing and one plus-failing task, consistent counts."""
    def evaluate(spec, benchmark_dir, expected_count):
        policy = policies.get(spec.benchmark_id, V2)
        if policy is FAIL:
            raise RuntimeError("Capability container failed for image synthetic: exit 2")
        cases = _cases(spec.benchmark_id)
        summary = {
            "benchmark_id": spec.benchmark_id, "display_name": spec.display_name, "status": "completed",
            "dataset": spec.benchmark_id.split("_", 1)[1], "case_count": 2,
            "evalplus_revision": "synthetic-revision", "sample_policy": "synthetic_first_2",
            "primary_metric": {"name": "pass_at_1_plus", "value": 0.5},
            "metrics": {"pass_at_1_base": 1.0, "pass_at_1_plus": 0.5, "passed_count": 1,
                        "failed_count": 1, "total_count": 2},
            "case_results": [
                {"task_id": cases[0]["task_id"], "base_passed": True, "plus_passed": True,
                 "passed": True, "failure_class": None},
                {"task_id": cases[1]["task_id"], "base_passed": True, "plus_passed": False,
                 "passed": False, "failure_class": "test_failed"},
            ],
        }
        if policy is not MISSING:
            summary["scoring_policy"] = policy
        return summary
    return evaluate


class BundleProducer(object):
    """Same surface the reader tests used before: setUp, doCleanups, run_suite, tempdir, benchmark_dir."""

    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-calibration-fixture-")

    def doCleanups(self):
        shutil.rmtree(self.tempdir, ignore_errors=True)

    def benchmark_dir(self, benchmark_id):
        return os.path.join(self.tempdir, "artifacts", "capability", benchmark_id)

    def run_suite(self, policies, benchmarks=("evalplus_humaneval",), evaluate=None):
        request = RunRequest(model="synthetic/model", backend="llama.cpp", tier="canary",
                             use_case="agentic_coding", output_dir=self.tempdir,
                             benchmark_check_ids=list(benchmarks), simulate=False)
        with mock.patch.object(capabilities, "_prepare_benchmark_cases", side_effect=_prepare), \
                mock.patch.object(capabilities, "_evaluate_benchmark", side_effect=evaluate or evaluator(policies)):
            return execute_capability_suite(_Adapter(), request)
