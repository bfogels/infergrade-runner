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

import collections
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from infergrade import capabilities
from infergrade import capability_calibration as cal
from infergrade.capabilities import execute_capability_suite
from infergrade.models import RunRequest

KEY = "evalplus_humaneval"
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


class Loaded(collections.namedtuple("Loaded", "documents observations admitted rejected withheld")):
    """One reader pass. ``admitted``: current_verified observations."""

    __slots__ = ()

    @property
    def kept(self):
        """Every observation neither rejected nor withheld (the stricter "nothing scored leaks" view)."""
        return [o for o in self.observations if o.get("admission_status") not in ("rejected", "withheld")]


def load_observations(*paths):
    """load_json_documents + extract_calibration_observations, collecting rejected and withheld runs."""
    rejected, withheld = [], []
    documents = cal.load_json_documents([str(p) for p in paths])
    observations = cal.extract_calibration_observations(
        documents, rejected_capability_runs=rejected, withheld_capability_runs=withheld)
    admitted = [o for o in observations if o.get("admission_status") == "current_verified"]
    return Loaded(documents, observations, admitted, rejected, withheld)


class BundleCase(unittest.TestCase):
    """Shared helpers for tests over real-writer EvalPlus bundles. Defines no tests of its own."""

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix="ig-cal-sources-"))
        self.addCleanup(shutil.rmtree, self.work)
        self.suite = BundleProducer()
        self.suite.setUp()
        self.addCleanup(self.suite.doCleanups)

    def bundle(self, name, policy=V3, retry=None):
        """Run the mocked suite; optionally re-run in the same directory (a retry)."""
        self.suite.run_suite({KEY: policy})
        if retry is not None:
            self.suite.run_suite({KEY: retry})
        target = self.work / name
        shutil.copytree(self.suite.tempdir, target)
        shutil.rmtree(self.suite.tempdir)
        os.makedirs(self.suite.tempdir)
        return target

    def run_dir(self, bundle):
        return bundle / "artifacts" / "capability" / KEY

    def copy_out(self, bundle, name, mutate=None):
        """A plain copy of the bundle's artifact, optionally edited, with no sibling summary."""
        target = self.work / name
        target.mkdir()
        payload = json.loads((self.run_dir(bundle) / "capability_run.json").read_text())
        if mutate:
            mutate(payload)
        (target / "capability_run.json").write_text(json.dumps(payload))
        return target

    def standalone(self, name, mutate=None, policy=V2):
        """A plain copy of one fresh writer-produced artifact, optionally edited, with no sibling summary."""
        return self.copy_out(self.bundle("src-" + name, policy=policy), name, mutate)

    def _edit_summary(self, bundle, mutate):
        path = self.run_dir(bundle) / "summary.json"
        summary = json.loads(path.read_text())
        mutate(summary)
        path.write_text(json.dumps(summary))

    def load(self, *paths):
        return load_observations(*paths)

    def extract(self, *paths):
        loaded = self.load(*paths)
        return loaded.documents, loaded.admitted, loaded.rejected
