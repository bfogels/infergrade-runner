"""EvalPlus composite cohorts never pool across scorer policies (synthetic result records only)."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import random
import sys
import unittest

sys.path.insert(0, "python/runner-core/src")

from infergrade import benchmark_readiness as br  # noqa: E402
from infergrade import capability_calibration as cal  # noqa: E402

V2 = "evalplus_pass_at_1_normalized_v2"
V3 = "evalplus_pass_at_1_plus_conjunction_v3"
CHECK = "evalplus_humaneval"
OTHER = "mmlu_pro_reference_v1"
VERSION = "synthetic_surface_score_v1"
POLICY = {"minimum_observations": 20, "minimum_model_families": 5, "minimum_parameter_bands": 3,
          "maximum_suite_ceiling_fraction": 0.5, "ceiling_fraction_confidence_level": 0.95}
SCALES = ("3b", "14b", "70b")
DROP = object()


def record(index, policy=V2, report_policy=DROP, extra_benchmark=False, result_extra=None, version=None):
    """A realistic flattened result record as the calibration reader ingests it."""
    component = {"benchmark_id": CHECK, "component_score": round(0.2 + 0.03 * (index % 20), 4),
                 "status": "completed"}
    if report_policy is not DROP:
        component["scoring_policy"] = report_policy
    reports = [component]
    results = {CHECK: {"status": "completed"}}
    if policy is not DROP:
        results[CHECK]["scoring_policy"] = policy
    results[CHECK].update(result_extra or {})
    if extra_benchmark:
        reports.append({"benchmark_id": OTHER, "component_score": 0.4 + 0.01 * index, "status": "completed"})
        results[OTHER] = {"status": "completed", "scoring_policy": "mmlu_policy"}
    return {"result_id": "r-%s-%d" % (policy if isinstance(policy, str) else "x", index),
            "model_family": "family%d" % (index % 6),
            "checkpoint_name": "model-%d-%s" % (index, SCALES[index % 3]),
            "capability": {"capability_score_details": {"score_version": version or VERSION, "score_ready": True,
                                                        "raw_attainment": 0.5},
                           "capability_component_reports": reports, "benchmark_results": results}}


def priority(records, check=CHECK, seed=None, version=VERSION):
    if seed is not None:
        records = list(records)
        random.Random(seed).shuffle(records)
    observations = cal.extract_calibration_observations(records, catalog={"benchmarks": []})
    composite = [o for o in observations if o.get("score_version") == version]
    return br._priority_check_metrics(check, "coding", composite, [], POLICY, {})


class EvalPlusCompositePolicyTests(unittest.TestCase):
    def test_twenty_known_records_of_one_policy_can_be_ready(self):
        for policy in (V2, V3):
            with self.subTest(policy):
                metrics = priority([record(i, policy) for i in range(20)])
                self.assertTrue(metrics["ready"], metrics.get("blockers"))
                self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s:%s" % (VERSION, policy))

    def test_ten_plus_ten_across_policies_never_pool(self):
        records = [record(i, V2) for i in range(10)] + [record(i + 10, V3) for i in range(10)]
        for seed in (None, 1, 2):
            with self.subTest(order=seed):
                metrics = priority(records, seed=seed)
                self.assertFalse(metrics["ready"])
                self.assertEqual(sorted(c["observation_count"] for c in metrics["evidence_cohorts"]), [10, 10])
                self.assertEqual(metrics["observed_evidence_count"], 20)  # evidence counts preserved
                self.assertEqual(metrics["unpooled_alternate_observation_count"], 10)

    def test_unverified_policy_cannot_justify_readiness_even_when_numerous(self):
        cases = {"missing": dict(policy=DROP), "unrecognized": dict(policy="evalplus_custom_v9"),
                 "conflicting": dict(policy=V3, report_policy=V2), "non-string": dict(policy=3)}
        for state, kwargs in cases.items():
            with self.subTest(state):
                metrics = priority([record(i, **kwargs) for i in range(30)])
                self.assertFalse(metrics["ready"])
                self.assertIn("composite_scorer_policy_unverified", metrics["blockers"])
                self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s:policy_%s" % (
                    VERSION, "unrecognized" if state == "non-string" else state))
                self.assertEqual(metrics["observed_evidence_count"], 30)

    def test_unknown_never_displaces_a_trustworthy_known_cohort(self):
        known = [record(i, V3) for i in range(20)]
        unknown = [record(i + 100, DROP) for i in range(40)]
        for seed in (None, 3, 4):
            with self.subTest(order=seed):
                metrics = priority(known + unknown, seed=seed)
                self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s:%s" % (VERSION, V3))
                self.assertTrue(metrics["ready"])
        small_known = [record(i, V2) for i in range(5)]
        metrics = priority(small_known + unknown)
        self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s:%s" % (VERSION, V2))
        self.assertFalse(metrics["ready"])  # too small, but still preferred over 40 unverified rows

    def test_same_policy_split_across_orders_is_one_cohort(self):
        records = [record(i, V2) for i in range(20)]
        self.assertEqual(priority(records)["selected_evidence_cohort"],
                         priority(list(reversed(records)))["selected_evidence_cohort"])

    def test_other_checks_keep_their_cohorts(self):
        metrics = priority([record(i, V2, extra_benchmark=True) for i in range(20)], check=OTHER)
        self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s" % VERSION)
        components = cal.extract_calibration_observations([record(0, V2, extra_benchmark=True)],
                                                          catalog={"benchmarks": []})[0]["components"]
        other = next(c for c in components if c["benchmark_id"] == OTHER)
        self.assertEqual(set(other), {"benchmark_id", "score"})


class ComponentIdentityTests(unittest.TestCase):
    """Writer shapes on 71d8a02d: benchmark_results[id] is the run summary (benchmark_id, status,
    scoring_policy, protocol_identity{benchmark_id, scoring_identity_sha256, ...})."""

    def test_contradictory_inner_ids_and_unsuccessful_status_cannot_be_ready(self):
        identity = {"benchmark_id": CHECK, "scoring_identity_sha256": "0" * 64}
        cases = {
            "summary names gpqa": ({"benchmark_id": "gpqa_reference_v1"}, "contradictory_id"),
            "summary names empty": ({"benchmark_id": ""}, "contradictory_id"),
            "summary id null": ({"benchmark_id": None}, "contradictory_id"),
            "identity names gpqa": ({"protocol_identity": dict(identity, benchmark_id="gpqa_reference_v1")},
                                    "contradictory_id"),
            "status failed": ({"status": "failed"}, "unsuccessful"),
            "status empty": ({"status": ""}, "unsuccessful"),
            "status partial": ({"status": "partial"}, "unsuccessful"),
        }
        for label, (extra, state) in cases.items():
            with self.subTest(label):
                metrics = priority([record(i, V2, result_extra=extra) for i in range(20)])
                self.assertFalse(metrics["ready"])
                self.assertIn("composite_scorer_policy_unverified", metrics["blockers"])
                self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s:policy_%s" % (VERSION, state))
                self.assertEqual(metrics["observed_evidence_count"], 20)

    def test_historical_missing_ids_stay_distinct_from_wrong_ones(self):
        identity = {"benchmark_id": CHECK, "scoring_identity_sha256": "0" * 64}
        for label, extra in (("no ids", {}), ("matching ids", {"benchmark_id": CHECK, "protocol_identity": identity}),
                             ("identity without id", {"protocol_identity": {"scoring_identity_sha256": "0" * 64}})):
            with self.subTest(label):
                metrics = priority([record(i, V3, result_extra=extra) for i in range(20)])
                self.assertTrue(metrics["ready"], metrics["blockers"])

    def test_trust_is_explicit_not_inferred_from_cohort_labels(self):
        odd = "surface_score:policy_missing"  # a legitimate version string containing the old marker
        metrics = priority([record(i, V2, extra_benchmark=True, version=odd) for i in range(20)],
                           check=OTHER, version=odd)
        self.assertEqual(metrics["selected_evidence_cohort"], "composite:%s" % odd)
        self.assertNotIn("composite_scorer_policy_unverified", metrics["blockers"])
        self.assertTrue(metrics["ready"], metrics["blockers"])


if __name__ == "__main__":
    unittest.main()
