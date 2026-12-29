"""EvalPlus scorer-policy guard: fresh evaluations must name a supported policy.

Synthetic fixtures only: case preparation and container evaluation are mocked;
no image, dataset, model, network or real evaluation is used.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import json
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import nullcontext
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import capabilities  # noqa: E402
from infergrade.capabilities import (  # noqa: E402
    CAPABILITY_BENCHMARKS,
    EVALPLUS_SCORING_POLICIES,
    _write_evalplus_capability_run_artifact,
    execute_capability_suite,
)
from infergrade.capability_contract import validate_current_capability_run_artifact  # noqa: E402
from infergrade.models import RunRequest  # noqa: E402

V2 = "evalplus_pass_at_1_normalized_v2"
V3 = "evalplus_pass_at_1_plus_conjunction_v3"
MISSING = object()


class _Adapter(object):
    def generate_text(self, request, prompt, max_tokens):
        return {"text": "    return 1", "status": "completed", "error": None}


def _cases(benchmark_id):
    prefix = "HumanEval" if benchmark_id == "evalplus_humaneval" else "Mbpp"
    return [{"case_id": "%s/%d" % (prefix, i), "task_id": "%s/%d" % (prefix, i),
             "prompt": "def f%d():\n" % i, "entry_point": "f%d" % i} for i in range(2)]


def fake_prepare(spec, benchmark_dir, tier):
    with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
        for case in _cases(spec.benchmark_id):
            handle.write(json.dumps(case) + "\n")
    with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump({"benchmark_id": spec.benchmark_id, "dataset": spec.benchmark_id.split("_", 1)[1],
                   "case_count": 2, "evalplus_revision": "synthetic-revision",
                   "sample_policy": "synthetic_first_2"}, handle)


def evaluator(policies):
    """Fake container evaluation returning a completed summary with the given policy per benchmark."""
    def fake_evaluate(spec, benchmark_dir, expected_count):
        policy = policies.get(spec.benchmark_id, V2)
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
    return fake_evaluate


class EvalPlusPolicyGuardTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-evalplus-policy-")
        self.addCleanup(shutil.rmtree, self.tempdir)

    def run_suite(self, policies, benchmarks=("evalplus_humaneval",), evaluate=None, **patches):
        request = RunRequest(model="synthetic/model", backend="llama.cpp", tier="canary",
                             use_case="agentic_coding", output_dir=self.tempdir,
                             benchmark_check_ids=list(benchmarks), simulate=False)
        with mock.patch.object(capabilities, "_prepare_benchmark_cases", side_effect=fake_prepare), \
                mock.patch.object(capabilities, "_evaluate_benchmark",
                                  side_effect=evaluate or evaluator(policies)):
            with mock.patch.multiple(capabilities, **patches) if patches else nullcontext():
                return execute_capability_suite(_Adapter(), request)

    def benchmark_dir(self, benchmark_id):
        return os.path.join(self.tempdir, "artifacts", "capability", benchmark_id)

    def test_v2_and_v3_are_accepted_and_labelled_exactly(self):
        for policy in (V2, V3):
            with self.subTest(policy):
                shutil.rmtree(self.tempdir)
                os.makedirs(self.tempdir)
                execution = self.run_suite({"evalplus_humaneval": policy})
                self.assertEqual(execution.status, "completed")
                self.assertEqual(execution.component_scores["evalplus_humaneval"], 0.5)
                with open(execution.artifacts["evalplus_humaneval"]["capability_run_path"], encoding="utf-8") as h:
                    artifact = json.load(h)
                self.assertEqual(validate_current_capability_run_artifact(artifact), [])
                self.assertEqual(artifact["protocol"]["scoring_policy"], policy)
                scored = [t for t in artifact["tasks"] if t["state"] == "scored"]
                self.assertEqual({t["scoring_policy"] for t in scored}, {policy})
                with open(os.path.join(self.benchmark_dir("evalplus_humaneval"), "summary.json"),
                          encoding="utf-8") as h:
                    self.assertEqual(json.load(h)["scoring_policy"], policy)

    def test_missing_malformed_or_unsupported_policy_is_a_benchmark_failure(self):
        for bad in (MISSING, {"private": "PRIVATE_POLICY_DATA"}, None, "", "  ", 2, ["evalplus_pass_at_1_normalized_v2"],
                    "EVALPLUS_PASS_AT_1_NORMALIZED_V2", "evalplus_pass_at_1_normalized_v1",
                    "evalplus_pass_at_1_plus_conjunction_v4"):
            with self.subTest(bad=repr(bad) if bad is not MISSING else "missing"):
                shutil.rmtree(self.tempdir)
                os.makedirs(self.tempdir)
                identity = mock.Mock(side_effect=AssertionError("identity computed before the policy guard"))
                execution = self.run_suite({"evalplus_humaneval": bad},
                                           _case_benchmark_protocol_identity=identity)
                identity.assert_not_called()
                result = execution.benchmark_results["evalplus_humaneval"]
                self.assertEqual(result["status"], "failed")
                self.assertIn("EvalPlus scorer policy", result["error"])
                self.assertNotIn("PRIVATE_POLICY_DATA", result["error"])
                self.assertNotIn("evalplus_humaneval", execution.component_scores)
                self.assertNotIn("capability_run_path", execution.artifacts["evalplus_humaneval"])
                self.assertFalse(os.path.exists(os.path.join(self.benchmark_dir("evalplus_humaneval"),
                                                             "capability_run.json")))
                with open(os.path.join(self.benchmark_dir("evalplus_humaneval"), "summary.json"),
                          encoding="utf-8") as h:
                    on_disk = json.load(h)
                self.assertEqual(on_disk["status"], "failed")
                self.assertNotIn("protocol_identity", on_disk)
                self.assertEqual(execution.status, "failed")

    def test_other_benchmark_still_completes_and_run_is_partial(self):
        execution = self.run_suite({"evalplus_humaneval": MISSING, "evalplus_mbpp": V3},
                                   benchmarks=("evalplus_humaneval", "evalplus_mbpp"))
        self.assertEqual(execution.status, "partial")
        self.assertEqual(execution.benchmark_results["evalplus_humaneval"]["status"], "failed")
        self.assertEqual(execution.benchmark_results["evalplus_mbpp"]["status"], "completed")
        self.assertEqual(execution.component_scores["evalplus_mbpp"], 0.5)

    def test_existing_failure_path_is_preserved(self):
        def broken(spec, benchmark_dir, expected_count):
            raise RuntimeError("Capability container failed for image synthetic: exit 2")
        execution = self.run_suite({}, evaluate=broken)
        result = execution.benchmark_results["evalplus_humaneval"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "Capability container failed for image synthetic: exit 2")

    def test_writer_has_no_invented_policy(self):
        spec = CAPABILITY_BENCHMARKS["evalplus_humaneval"]
        request = RunRequest(model="synthetic/model", backend="llama.cpp", tier="canary",
                             use_case="agentic_coding", output_dir=self.tempdir,
                             benchmark_check_ids=["evalplus_humaneval"], simulate=False)
        cases = _cases("evalplus_humaneval")
        predictions = [{"case_id": c["case_id"], "task_id": c["task_id"], "completion": "    return 1",
                        "generation_status": "completed"} for c in cases]
        summary = evaluator({"evalplus_humaneval": MISSING})(spec, self.tempdir, 2)
        with self.assertRaisesRegex(ValueError, "EvalPlus scorer policy is missing or unsupported"):
            _write_evalplus_capability_run_artifact(request, spec, self.tempdir, cases, predictions, summary)
        self.assertFalse(os.path.exists(os.path.join(self.tempdir, "capability_run.json")))
        self.assertEqual(EVALPLUS_SCORING_POLICIES, {V2, V3})


if __name__ == "__main__":
    unittest.main()
