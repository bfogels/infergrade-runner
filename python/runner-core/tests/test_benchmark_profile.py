import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from infergrade import benchmark_profile
from infergrade.capabilities import CAPABILITY_REGISTRY_VERSION
from infergrade.utils import stable_hash


PRIVATE_SENTINELS = (
    "SYNTHETIC_PROMPT_TEXT",
    "SYNTHETIC_RESPONSE_TEXT",
    "/private/synthetic/path",
    "SYNTHETIC_MODEL_NAME",
    "synthetic-runner-label",
    "qb_synthetic_bundle",
    "res_synthetic_result",
    "synthetic/case-1",
    "0.987654",
)
# Shaped like a legitimate identifier so a token or regex filter alone would let it through.
UNTRUSTED_MARKER = "SYNTHETICNOTE731"


def _identity(benchmark_id):
    payload = {
        "benchmark_id": benchmark_id,
        "identity_version": "benchmark_protocol_identity_v1",
        "registry_version": CAPABILITY_REGISTRY_VERSION,
        "input_identity_sha256": "1" * 64,
        "scoring_identity_sha256": "2" * 64,
        "generation_identity_sha256": "3" * 64,
    }
    payload["fingerprint_sha256"] = stable_hash(payload, length=64)
    return payload


def _aggregate(results, scored_ids):
    payload = {
        "identity_version": "benchmark_protocol_identity_v1",
        "status": "complete",
        "check_fingerprints": {
            benchmark_id: results[benchmark_id]["protocol_identity"]["fingerprint_sha256"]
            for benchmark_id in sorted(scored_ids)
        },
        "missing_benchmark_ids": [],
    }
    payload["fingerprint_sha256"] = stable_hash(payload, length=64)
    return payload


def _rows(total, success=None):
    """Consistent per-case rows: unique ids, and ``correct`` flags when ``success`` is given."""

    rows = []
    for index in range(total):
        row = {"case_id": "synthetic/case-%d" % (index + 1), "task_id": "synthetic/task-%d" % (index + 1)}
        if success is not None:
            row.update({"expected": "A", "predicted": "A" if index < success else "B", "correct": index < success})
        rows.append(row)
    rows[0].update({"prompt": "SYNTHETIC_PROMPT_TEXT", "response": "SYNTHETIC_RESPONSE_TEXT"})
    return rows


def _common(benchmark_id, metric, value, metrics, total):
    return {
        "benchmark_id": benchmark_id,
        "display_name": "synthetic",
        "status": "completed",
        "primary_metric": {"name": metric, "value": value},
        "metrics": metrics,
        "total_cases": total,
        "completed_cases": total,
        "generation_failure_count": 0,
        "generation_failure_rate": 0.0,
        "generation_failure_severity": "none",
        "model_output_failure_count": 0,
        "unscored_generation_failure_count": 0,
        "unscored_generation_failure_severity": "none",
        "container_runtime": {"container_image": "synthetic"},
        "case_results": _rows(total),
        "artifacts": {"results_path": "/private/synthetic/path/results.json"},
        "protocol_identity": _identity(benchmark_id),
        "task_performance": {"output_token_budget_min": 64, "output_token_budget_max": 64},
    }


def _evalplus(benchmark_id, dataset, passed, total, base):
    result = _common(
        benchmark_id,
        "pass_at_1_plus",
        round(passed / float(total), 6),
        {
            "pass_at_1_base": base,
            "pass_at_1_plus": round(passed / float(total), 6),
            "passed_count": passed,
            "failed_count": total - passed,
            "total_count": total,
        },
        total,
    )
    result.update(
        {
            "dataset": dataset,
            "case_count": total,
            "evalplus_revision": "f" * 40,
            "sample_policy": "%s_sha256_rank_%d_from_evalplus_revision_v1" % (dataset, total),
            "scoring_policy": "evalplus_pass_at_1_plus_conjunction_v3",
            "completion_normalization": {
                "policy": "evalplus_code_completion_v1",
                "total_count": total,
                "changed_count": 2,
                "failed_count": 0,
                "method_counts": {},
            },
        }
    )
    return result


def synthetic_result():
    ifeval = _common(
        "ifeval",
        "prompt_strict_accuracy",
        0.6,
        {
            "prompt_strict_correct_count": 15,
            "total_count": 25,
            "prompt_strict_accuracy": 0.6,
            "instruction_strict_accuracy": 0.7,
            "prompt_loose_accuracy": 0.68,
            "instruction_loose_accuracy": 0.76,
        },
        25,
    )
    ifeval["output_shape_gate"] = {
        "policy_id": "visible_response_output_shape_gate_v1",
        "status": "passed",
        "evaluated_count": 25,
    }
    mmlu = _common(
        "mmlu_pro_reference_v1",
        "accuracy",
        0.39,
        {"accuracy": 0.39, "correct_count": 39, "total_count": 100, "invalid_count": 0, "malformed_output_count": 0},
        100,
    )
    mmlu["case_results"] = _rows(100, success=39)
    mmlu["scoring_policy"] = "exact_multiple_choice_letter_accuracy_v4"
    mmlu["output_shape_gate"] = {
        "policy_id": "multiple_choice_output_shape_gate_v2",
        "status": "passed",
        "evaluated_count": 100,
        "expected_label_counts": {"A": 100},
    }
    mmlu["primary_metric_uncertainty"] = {
        "method": "wilson_score_interval",
        "confidence_level": 0.95,
        "observation_unit": "task",
        "success_count": 39,
        "observation_count": 100,
        "lower_bound": 0.300169,
        "upper_bound": 0.48797,
    }
    exact = _common(
        "reasoning_exact_answer_v1", "exact_answer_accuracy", 0.5, {"correct_count": 1, "total_count": 2}, 2
    )
    results = {
        "ifeval": ifeval,
        "mmlu_pro_reference_v1": mmlu,
        "evalplus_humaneval": _evalplus("evalplus_humaneval", "humaneval", 10, 20, 0.6),
        "evalplus_mbpp": _evalplus("evalplus_mbpp", "mbpp", 15, 25, 0.64),
        "reasoning_exact_answer_v1": exact,
    }
    scored = sorted(results)
    metrics = {
        "ifeval": ("prompt_strict_accuracy", 640, "decision"),
        "mmlu_pro_reference_v1": ("accuracy", 64, "reference"),
        "evalplus_humaneval": ("pass_at_1_plus", 512, "reference"),
        "evalplus_mbpp": ("pass_at_1_plus", 512, "reference"),
        "reasoning_exact_answer_v1": ("exact_answer_accuracy", 32, "decision"),
    }
    return {
        "spec_version": "0.1-draft",
        "bundle_id": "qb_synthetic_bundle",
        "result_id": "res_synthetic_result",
        "configuration": {"model_instance_name": "SYNTHETIC_MODEL_NAME"},
        "execution": {"simulated": False},
        "provenance": {"source_bundle_origin": "infergrade_runner", "submitter": "synthetic-runner-label"},
        "capability": {
            "use_case": "reasoning",
            "benchmark_tier": "standard",
            "capability_run_count": 1,
            "benchmark_registry_version": CAPABILITY_REGISTRY_VERSION,
            "benchmark_registry": [
                {"benchmark_id": key, "primary_metric_name": value[0], "generation_max_tokens": value[1]}
                for key, value in metrics.items()
            ],
            "benchmark_selection": {
                "benchmark_checks": [
                    {
                        "check_id": key,
                        "primary_score_metric": value[0],
                        "evidence_lane_id": value[2],
                        "generation_constraint_id": "mmlu_choice_a_j_grammar_v1"
                        if key == "mmlu_pro_reference_v1"
                        else None,
                    }
                    for key, value in metrics.items()
                ]
            },
            "benchmark_results": results,
            "benchmark_coverage": {
                "planned_benchmark_ids": scored,
                "scored_benchmark_ids": scored,
                "missing_benchmark_ids": [],
                "coverage_state": "complete",
            },
            "benchmark_protocol_identity": _aggregate(results, scored),
            "capability_component_scores": {key: results[key]["primary_metric"]["value"] for key in scored},
            "capability_score": 0.123456,
            "capability_score_method": "weighted_primary_metric_v2",
            "capability_state": "scored",
            "capability_status": "completed",
            "capability_score_details": {
                "score_label": "Local reasoning score",
                "score_version": "local_reasoning_score_v2",
                "components": [
                    {"benchmark_id": "mmlu_pro_reference_v1", "score_role": "headline_component", "weight": 0.8},
                    {"benchmark_id": "reasoning_exact_answer_v1", "score_role": "headline_component", "weight": 0.2},
                ],
                "diagnostic_components": [
                    {"benchmark_id": "gpqa_diamond_reference_v1", "score": 0.987654, "score_role": "diagnostic_only"}
                ],
            },
            "capability_artifacts": {"ifeval": {"summary_path": "/private/synthetic/path/summary.json"}},
        },
    }


def _observation(profile, check_id):
    return [row for row in profile["established_benchmark_observations"] if row["check_id"] == check_id][0]


def _resign(document):
    capability = document["capability"]
    for benchmark_id, result in capability["benchmark_results"].items():
        identity = dict(result["protocol_identity"])
        identity.pop("fingerprint_sha256", None)
        identity["fingerprint_sha256"] = stable_hash(identity, length=64)
        result["protocol_identity"] = identity
    capability["benchmark_protocol_identity"] = _aggregate(
        capability["benchmark_results"], capability["benchmark_coverage"]["scored_benchmark_ids"]
    )


class BenchmarkProfileTests(unittest.TestCase):
    def test_synthetic_control_observes_each_supported_check(self):
        profile = benchmark_profile.build_profile(synthetic_result())
        expected = {
            "ifeval": (0.6, 15, 25, "prompt"),
            "mmlu_pro_reference_v1": (0.39, 39, 100, "task"),
            "evalplus_humaneval": (0.5, 10, 20, "task"),
            "evalplus_mbpp": (0.6, 15, 25, "task"),
        }
        self.assertEqual(profile["source"]["protocol_identity_validation"], "pass")
        for check_id, (value, success, total, unit) in expected.items():
            row = _observation(profile, check_id)
            self.assertEqual(row["state"], "observed", (check_id, row["reason_codes"]))
            self.assertEqual(row["reason_codes"], [])
            self.assertEqual(row["observed_score"]["value"], value)
            self.assertEqual(row["counts"]["success_count"], success)
            self.assertEqual(row["counts"]["observation_count"], total)
            self.assertEqual(row["counts"]["observation_unit"], unit)
            self.assertEqual(row["tier"], "standard")
            self.assertEqual(row["comparability"], "local_only_not_lab_equivalent")
            self.assertEqual(row["protocol"]["protocol_identity"], "verified")
            self.assertEqual(row["protocol"]["selection"], "selected_count_only")
        self.assertEqual(_observation(profile, "mmlu_pro_reference_v1")["scope"], "local_adapted_reference")
        self.assertEqual(_observation(profile, "mmlu_pro_reference_v1")["uncertainty"]["lower_bound"], 0.300169)
        self.assertIsNone(_observation(profile, "ifeval")["uncertainty"])
        self.assertEqual(_observation(profile, "ifeval")["protocol"]["scoring_policy"], "none_recorded")
        self.assertEqual(profile["not_profiled_check_ids"], ["reasoning_exact_answer_v1"])

    def test_historical_composite_is_copied_and_no_new_scalar_is_emitted(self):
        profile = benchmark_profile.build_profile(synthetic_result())
        composite = profile["historical_local_composite"]
        self.assertEqual(composite["score"], 0.123456)
        self.assertEqual(composite["label"], "Local reasoning score")
        self.assertEqual(composite["diagnostic_component_count"], 1)
        self.assertEqual(
            set(profile),
            {
                "profile_version",
                "experimental",
                "source",
                "established_benchmark_observations",
                "historical_local_composite",
                "not_profiled_check_ids",
                "limitations",
            },
        )
        self.assertTrue(profile["experimental"])

    def test_input_document_and_file_are_not_mutated(self):
        document = synthetic_result()
        before = copy.deepcopy(document)
        benchmark_profile.build_profile(document)
        self.assertEqual(document, before)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "result.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(document, handle)
            with open(path, "rb") as handle:
                raw_before = handle.read()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(benchmark_profile.main([path, "--format", "json"]), 0)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), raw_before)
            self.assertEqual(os.listdir(directory), ["result.json"])

    def test_outputs_exclude_private_text_ids_hashes_and_diagnostic_scores(self):
        profile = benchmark_profile.build_profile(synthetic_result())
        for rendered in (json.dumps(profile), benchmark_profile.render_text(profile)):
            for sentinel in PRIVATE_SENTINELS:
                self.assertNotIn(sentinel, rendered)
            self.assertNotIn("1" * 16, rendered)
            self.assertNotIn("f" * 16, rendered)
            self.assertNotRegex(rendered, r"[0-9a-f]{12,}")

    def test_missing_and_absent_capability_are_explicit(self):
        document = synthetic_result()
        del document["capability"]["benchmark_results"]["ifeval"]
        document["capability"]["benchmark_coverage"]["scored_benchmark_ids"].remove("ifeval")
        _resign(document)
        row = _observation(benchmark_profile.build_profile(document), "ifeval")
        self.assertEqual((row["state"], row["reason_codes"], row["observed_score"]), ("not_in_result", ["not_in_result"], None))

        document = synthetic_result()
        document["capability"] = None
        profile = benchmark_profile.build_profile(document)
        self.assertEqual({row["state"] for row in profile["established_benchmark_observations"]}, {"not_in_result"})
        self.assertFalse(profile["historical_local_composite"]["present"])

    def test_fail_closed_controls(self):
        def set_path(path, value):
            def mutate(document):
                target = document
                for key in path[:-1]:
                    target = target[key]
                if value is KeyError:
                    del target[path[-1]]
                else:
                    target[path[-1]] = value
            return mutate

        results = ("capability", "benchmark_results")
        cases = [
            ("simulated", "mmlu_pro_reference_v1", set_path(("execution", "simulated"), True), "not_real_local_run", False),
            ("unrecorded", "ifeval", set_path(("execution", "simulated"), KeyError), "not_real_local_run", False),
            ("demo", "evalplus_mbpp", set_path(("provenance", "source_bundle_origin"), "infergrade_demo_fixture"), "demo_fixture", False),
            ("tier", "ifeval", set_path(("capability", "benchmark_tier"), KeyError), "tier_not_recorded", False),
            ("partial", "ifeval", set_path(results + ("ifeval", "status"), "partial"), "status_partial", False),
            ("counts", "mmlu_pro_reference_v1", set_path(results + ("mmlu_pro_reference_v1", "metrics", "correct_count"), 40), "count_value_mismatch", True),
            ("denominator", "mmlu_pro_reference_v1", set_path(results + ("mmlu_pro_reference_v1", "total_cases"), 101), "denominator_mismatch", True),
            ("loose", "ifeval", set_path(results + ("ifeval", "primary_metric", "name"), "prompt_loose_accuracy"), "primary_metric_name_mismatch", True),
            ("gate", "mmlu_pro_reference_v1", set_path(results + ("mmlu_pro_reference_v1", "output_shape_gate", "status"), "blocked"), "output_shape_gate_not_passed", True),
            ("no_gate", "ifeval", set_path(results + ("ifeval", "output_shape_gate"), KeyError), "output_shape_gate_missing", True),
            ("legacy", "evalplus_humaneval", set_path(results + ("evalplus_humaneval", "scoring_policy"), "evalplus_pass_at_1_normalized_v2"), "scoring_policy_unsupported", True),
            ("base", "evalplus_humaneval", set_path(results + ("evalplus_humaneval", "metrics", "pass_at_1_base"), 0.4), "evalplus_base_plus_contradiction", True),
            ("dataset", "evalplus_mbpp", set_path(results + ("evalplus_mbpp", "dataset"), "humaneval"), "evalplus_dataset_mismatch", True),
            ("unscored", "evalplus_mbpp", set_path(results + ("evalplus_mbpp", "unscored_generation_failure_severity"), "partial"), "unscored_generation_failures", True),
            ("component", "ifeval", set_path(("capability", "capability_component_scores", "ifeval"), 0.9), "component_score_mismatch", True),
            ("interval", "mmlu_pro_reference_v1", set_path(results + ("mmlu_pro_reference_v1", "primary_metric_uncertainty", "success_count"), 38), "uncertainty_contradicts_counts", True),
            ("registry", "evalplus_mbpp", set_path(("capability", "benchmark_registry"), []), "registry_entry_missing", True),
            ("identity", "ifeval", set_path(results + ("ifeval", "protocol_identity", "input_identity_sha256"), "9" * 64), "protocol_identity_invalid", False),
            ("aggregate", "mmlu_pro_reference_v1", set_path(("capability", "benchmark_protocol_identity", "fingerprint_sha256"), "8" * 64), "aggregate_protocol_identity_invalid", False),
        ]
        for name, check_id, mutate, reason, resign in cases:
            with self.subTest(name):
                document = synthetic_result()
                mutate(document)
                if resign:
                    _resign(document)
                row = _observation(benchmark_profile.build_profile(document), check_id)
                self.assertEqual(row["state"], "unavailable")
                self.assertIn(reason, row["reason_codes"])
                self.assertIsNone(row["observed_score"])
                self.assertIsNone(row["uncertainty"])
                self.assertIsNone(row["counts"]["success_count"])
                self.assertEqual(row["protocol"]["selection"], "selected_count_only")

    def test_malformed_field_types_fail_closed_without_raising(self):
        document = synthetic_result()
        results = document["capability"]["benchmark_results"]
        results["mmlu_pro_reference_v1"]["scoring_policy"] = ["unhashable"]
        results["ifeval"]["primary_metric"] = {"name": "prompt_strict_accuracy", "value": True}
        results["evalplus_humaneval"]["metrics"] = ["not", "a", "dict"]
        results["evalplus_mbpp"] = "not a result"
        document["capability"]["benchmark_coverage"]["scored_benchmark_ids"].append({"bad": 1})
        profile = benchmark_profile.build_profile(document)
        for row in profile["established_benchmark_observations"]:
            self.assertEqual(row["state"], "unavailable", row["check_id"])
            self.assertIsNone(row["observed_score"])
        self.assertIn("scoring_policy_unsupported", _observation(profile, "mmlu_pro_reference_v1")["reason_codes"])
        self.assertIn("benchmark_result_malformed", _observation(profile, "evalplus_mbpp")["reason_codes"])

    def test_native_ifeval_scorer_requires_evaluator_identity(self):
        document = synthetic_result()
        ifeval = document["capability"]["benchmark_results"]["ifeval"]
        ifeval["scoring_policy"] = "ifeval_native_packaged_v1"
        ifeval.pop("container_runtime")
        _resign(document)
        row = _observation(benchmark_profile.build_profile(document), "ifeval")
        self.assertEqual(row["state"], "unavailable")
        self.assertIn("scorer_identity_missing", row["reason_codes"])
        ifeval["native_evaluator"] = {"evaluator": "synthetic"}
        row = _observation(benchmark_profile.build_profile(document), "ifeval")
        self.assertEqual((row["state"], row["protocol"]["scorer_path"]), ("observed", "native_evaluator"))

    def test_unclassified_failures_are_unavailable(self):
        for check in ("ifeval", "mmlu_pro_reference_v1", "evalplus_humaneval", "evalplus_mbpp"):
            with self.subTest(check=check):
                document = synthetic_result()
                result = document["capability"]["benchmark_results"][check]
                result.update(completed_cases=result["total_cases"] - 3, generation_failure_count=3)
                _resign(document)
                row = _observation(benchmark_profile.build_profile(document), check)
                self.assertEqual(row["state"], "unavailable")
                self.assertIn("generation_failure_accounting_mismatch", row["reason_codes"])

    def test_saved_interval_must_match_runner_bounds_and_level(self):
        check = "mmlu_pro_reference_v1"
        for change in (
            {"confidence_level": 95}, {"confidence_level": -3},
            {"lower_bound": 0, "upper_bound": 1}, {"lower_bound": 0.30017},
        ):
            with self.subTest(change=change):
                document = synthetic_result()
                document["capability"]["benchmark_results"][check]["primary_metric_uncertainty"].update(change)
                _resign(document)
                row = _observation(benchmark_profile.build_profile(document), check)
                self.assertEqual(row["state"], "unavailable")
                self.assertIsNone(row["uncertainty"])
                self.assertIn("uncertainty_contradicts_counts", row["reason_codes"])

    def test_model_output_failures_remain_observed_with_caveat(self):
        document = synthetic_result()
        ifeval = document["capability"]["benchmark_results"]["ifeval"]
        ifeval.update({"completed_cases": 23, "generation_failure_count": 2, "model_output_failure_count": 2})
        row = _observation(benchmark_profile.build_profile(document), "ifeval")
        self.assertEqual(row["state"], "observed")
        self.assertIn("2 responses could not be normalized and were scored as wrong.", row["caveats"])

    def test_cli_formats_and_refusals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "result.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(synthetic_result(), handle)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(benchmark_profile.main([path]), 0)
            self.assertIn("Historical local composite (copied unchanged", stdout.getvalue())
            self.assertIn("MMLU-Pro reference", stdout.getvalue())
            for name, content in (("list.json", "[]"), ("bad.json", "{"), ("other.json", '{"a": 1}')):
                bad = os.path.join(directory, name)
                with open(bad, "w", encoding="utf-8") as handle:
                    handle.write(content)
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(benchmark_profile.main([bad, "--format", "json"]), 2)
                self.assertNotIn(directory, stderr.getvalue())
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(benchmark_profile.main([os.path.join(directory, "missing.json")]), 2)
            self.assertNotIn(directory, stderr.getvalue())

    def test_known_display_values_stay_useful(self):
        profile = benchmark_profile.build_profile(synthetic_result())
        self.assertEqual(profile["source"]["spec_version"], "0.1-draft")
        self.assertEqual(profile["source"]["benchmark_registry_version"], CAPABILITY_REGISTRY_VERSION)
        self.assertEqual(profile["source"]["use_case"], "reasoning")
        mmlu = _observation(profile, "mmlu_pro_reference_v1")
        self.assertEqual(mmlu["evidence_lane"], "reference")
        self.assertEqual(mmlu["protocol"]["generation_constraint"], "mmlu_choice_a_j_grammar_v1")
        self.assertEqual(_observation(profile, "ifeval")["evidence_lane"], "decision")
        self.assertEqual(_observation(profile, "ifeval")["protocol"]["generation_constraint"], "none_recorded")
        composite = profile["historical_local_composite"]
        self.assertEqual(
            (composite["score_method"], composite["score_version"], composite["capability_state"], composite["capability_status"]),
            ("weighted_primary_metric_v2", "local_reasoning_score_v2", "scored", "completed"),
        )
        self.assertEqual(
            [(row["check_id"], row["role"]) for row in composite["components"]],
            [("mmlu_pro_reference_v1", "headline_component"), ("reasoning_exact_answer_v1", "headline_component")],
        )

    def test_untrusted_strings_are_never_emitted_as_metadata(self):
        document = synthetic_result()
        capability = document["capability"]
        document["spec_version"] = UNTRUSTED_MARKER
        capability["benchmark_results"][UNTRUSTED_MARKER] = {}
        capability["benchmark_results"]["%s_v1" % UNTRUSTED_MARKER.lower()] = {}
        capability["benchmark_registry_version"] = UNTRUSTED_MARKER
        for check in capability["benchmark_selection"]["benchmark_checks"]:
            check["evidence_lane_id"] = UNTRUSTED_MARKER
            check["generation_constraint_id"] = UNTRUSTED_MARKER
        capability["capability_score_method"] = UNTRUSTED_MARKER
        capability["capability_state"] = UNTRUSTED_MARKER
        capability["capability_status"] = UNTRUSTED_MARKER
        details = capability["capability_score_details"]
        details["score_label"] = "Local %s score" % UNTRUSTED_MARKER
        details["score_version"] = UNTRUSTED_MARKER
        details["components"].append({"benchmark_id": UNTRUSTED_MARKER, "score_role": UNTRUSTED_MARKER, "weight": 0.1})
        profile = benchmark_profile.build_profile(document)
        for rendered in (json.dumps(profile), benchmark_profile.render_text(profile)):
            self.assertNotIn(UNTRUSTED_MARKER, rendered)
            self.assertNotIn(UNTRUSTED_MARKER.lower(), rendered)
        self.assertEqual(profile["source"]["spec_version"], "unrecognized")
        self.assertEqual(profile["source"]["benchmark_registry_version"], "unrecognized")
        self.assertEqual(profile["not_profiled_check_ids"], ["reasoning_exact_answer_v1", "unrecognized"])
        mmlu = _observation(profile, "mmlu_pro_reference_v1")
        self.assertEqual((mmlu["evidence_lane"], mmlu["protocol"]["generation_constraint"]), ("unrecognized", "unrecognized"))
        self.assertIn("A runtime answer constraint was recorded for this check.", mmlu["caveats"])
        composite = profile["historical_local_composite"]
        for field in ("label", "score_method", "score_version", "capability_state", "capability_status"):
            self.assertEqual(composite[field], "unrecognized", field)
        self.assertEqual(composite["components"][-1], {"check_id": "unrecognized", "role": "unrecognized", "weight": 0.1})
        self.assertEqual(composite["score"], 0.123456)

    def test_strict_json_refusals_cover_text_and_json_output(self):
        valid = json.dumps(synthetic_result())
        huge = synthetic_result()
        huge["capability"]["benchmark_results"]["mmlu_pro_reference_v1"]["primary_metric"]["value"] = 10 ** 350
        wide = synthetic_result()
        wide["capability"]["capability_score"] = 2 ** 64
        inputs = {
            "huge_int": json.dumps(huge),
            "wide_int": json.dumps(wide),
            "overflow_float": valid.replace('"capability_score": 0.123456', '"capability_score": 1e400'),
            "nan": valid.replace('"capability_score": 0.123456', '"capability_score": NaN'),
            "infinity": valid.replace('"capability_score": 0.123456', '"capability_score": -Infinity'),
            "duplicate_top": valid[:-1] + ', "spec_version": "%s"}' % UNTRUSTED_MARKER,
            "duplicate_nested": valid.replace('"capability_score": 0.123456', '"capability_score": 0.1, "capability_score": 0.2'),
            "deep": valid[:-1] + ', "extra": %s%s}' % ("[" * 80, "]" * 80),
            "recursion": "[" * 100000 + "]" * 100000,
            "truncated": valid[:200],
            "empty": "",
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, content in inputs.items():
                path = os.path.join(directory, "%s-%s.json" % (UNTRUSTED_MARKER, name))
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(content)
                for output_format in ("text", "json"):
                    with self.subTest(name, output_format=output_format):
                        stdout, stderr = io.StringIO(), io.StringIO()
                        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                            self.assertEqual(benchmark_profile.main([path, "--format", output_format]), 2)
                        self.assertEqual(stdout.getvalue(), "")
                        self.assertTrue(stderr.getvalue().startswith("benchmark_profile: input "), stderr.getvalue()[:80])
                        self.assertLess(len(stderr.getvalue()), 80)
                        self.assertNotIn(UNTRUSTED_MARKER, stderr.getvalue())
                        self.assertNotIn(directory, stderr.getvalue())
            path = os.path.join(directory, "%s-bad.json" % UNTRUSTED_MARKER)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(inputs["huge_int"])
            with open(os.path.join(directory, "%s-dup.json" % UNTRUSTED_MARKER), "w", encoding="utf-8") as handle:
                handle.write(inputs["duplicate_top"])
            source_root = os.path.dirname(os.path.dirname(os.path.abspath(benchmark_profile.__file__)))
            for name in ("bad", "dup"):
                for output_format in ("text", "json"):
                    with self.subTest("subprocess", name=name, output_format=output_format):
                        completed = subprocess.run(
                            [sys.executable, "-B", "-m", "infergrade.benchmark_profile",
                             os.path.join(directory, "%s-%s.json" % (UNTRUSTED_MARKER, name)), "--format", output_format],
                            capture_output=True, text=True, timeout=60,
                            env=dict(os.environ, PYTHONPATH=source_root),
                        )
                        self.assertEqual(completed.returncode, 2)
                        self.assertEqual(completed.stdout, "")
                        self.assertNotIn("Traceback", completed.stderr)
                        self.assertNotIn(UNTRUSTED_MARKER, completed.stderr)

    def test_huge_numbers_passed_directly_fail_closed_without_raising(self):
        document = synthetic_result()
        results = document["capability"]["benchmark_results"]
        results["mmlu_pro_reference_v1"]["primary_metric"]["value"] = 10 ** 350
        results["ifeval"]["metrics"]["total_count"] = 10 ** 350
        document["capability"]["capability_score"] = 10 ** 350
        profile = benchmark_profile.build_profile(document)
        for check_id in ("mmlu_pro_reference_v1", "ifeval"):
            self.assertEqual(_observation(profile, check_id)["state"], "unavailable")
        self.assertIn("primary_metric_out_of_range", _observation(profile, "mmlu_pro_reference_v1")["reason_codes"])
        self.assertIn("counts_missing", _observation(profile, "ifeval")["reason_codes"])
        self.assertFalse(profile["historical_local_composite"]["present"])
        benchmark_profile.render_text(profile)

    def test_contradictory_case_results_are_refused(self):
        mmlu = ("capability", "benchmark_results", "mmlu_pro_reference_v1", "case_results")
        mbpp = ("capability", "benchmark_results", "evalplus_mbpp", "case_results")

        def at(document, path):
            for key in path:
                document = document[key]
            return document

        def flip(rows):
            rows[0]["correct"] = not rows[0]["correct"]

        def duplicate(rows):
            rows[1]["task_id"] = rows[0]["task_id"]

        def drop_id(rows):
            rows[2].pop("task_id")
            rows[2].pop("case_id")

        def text_flag(rows):
            rows[3]["correct"] = "true"

        cases = [
            ("flipped_flag", mmlu, flip, "case_results_correctness_mismatch"),
            ("text_flag", mmlu, text_flag, "case_results_correctness_mismatch"),
            ("missing_row", mmlu, lambda rows: rows.pop(), "case_results_count_mismatch"),
            ("extra_row", mbpp, lambda rows: rows.append({"task_id": "synthetic/extra"}), "case_results_count_mismatch"),
            ("duplicate_id", mmlu, duplicate, "case_results_id_invalid"),
            ("duplicate_id_evalplus", mbpp, duplicate, "case_results_id_invalid"),
            ("missing_id", mbpp, drop_id, "case_results_id_invalid"),
            ("row_not_object", mbpp, lambda rows: rows.__setitem__(0, "row"), "case_results_malformed"),
        ]
        for name, path, mutate, reason in cases:
            with self.subTest(name):
                document = synthetic_result()
                mutate(at(document, path))
                row = _observation(benchmark_profile.build_profile(document), path[2])
                self.assertEqual(row["state"], "unavailable")
                self.assertIn(reason, row["reason_codes"])
                self.assertIsNone(row["observed_score"])
                self.assertIsNone(row["counts"]["success_count"])
        with self.subTest("not_a_list"):
            document = synthetic_result()
            at(document, mmlu[:-1])["case_results"] = {"rows": []}
            row = _observation(benchmark_profile.build_profile(document), "mmlu_pro_reference_v1")
            self.assertEqual((row["state"], row["reason_codes"]), ("unavailable", ["case_results_malformed"]))

    def test_case_results_absent_or_legitimately_wrong_stay_observed(self):
        document = synthetic_result()
        del document["capability"]["benchmark_results"]["ifeval"]["case_results"]
        document["capability"]["benchmark_results"]["evalplus_humaneval"]["case_results"] = None
        mmlu = document["capability"]["benchmark_results"]["mmlu_pro_reference_v1"]
        # A completed but malformed answer is a scored-wrong row; it is counted, never re-graded.
        mmlu["case_results"][-1].update({"predicted": None, "correct": False})
        mmlu["metrics"].update({"invalid_count": 1, "malformed_output_count": 1})
        mmlu["case_results"][0]["expected"] = "C"
        mbpp = document["capability"]["benchmark_results"]["evalplus_mbpp"]
        mbpp.update({"completed_cases": 24, "generation_failure_count": 1, "model_output_failure_count": 1})
        profile = benchmark_profile.build_profile(document)
        for check_id in ("ifeval", "evalplus_humaneval", "mmlu_pro_reference_v1", "evalplus_mbpp"):
            row = _observation(profile, check_id)
            self.assertEqual((row["state"], row["reason_codes"]), ("observed", []), check_id)
        self.assertEqual(_observation(profile, "mmlu_pro_reference_v1")["counts"]["success_count"], 39)
        self.assertIn(
            "1 response could not be normalized and was scored as wrong.",
            _observation(profile, "evalplus_mbpp")["caveats"],
        )


if __name__ == "__main__":
    unittest.main()
