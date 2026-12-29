import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import unittest
from copy import deepcopy

from infergrade.benchmark_catalog import load_capability_catalog
from infergrade.benchmark_readiness import audit_benchmark_readiness
from infergrade.selection_identity import (
    SORTED_JSON_STRING_ARRAY_SHA256_V1,
    selection_digest,
)


class BenchmarkReadinessTests(unittest.TestCase):
    def test_missing_corpus_evidence_fails_closed_even_when_scoped_facets_exist(self):
        report = audit_benchmark_readiness([], load_capability_catalog())

        self.assertEqual(report["artifact_spec_version"], "0.8.0")
        self.assertTrue(report["catalog_tier_sampling_valid"])
        self.assertEqual(report["materialized_native_fixture_count"], 6)
        self.assertEqual(report["native_tier_coverage_contract_count"], 2)
        self.assertEqual(report["verified_static_fixture_manifest_count"], 1)
        self.assertEqual(report["verified_tier_coverage_contract_count"], 4)
        self.assertEqual(report["declared_selection_digest_algorithm_count"], 16)
        self.assertEqual(report["materialized_selection_digest_verified_count"], 8)
        self.assertEqual(report["runtime_only_selection_digest_contract_count"], 8)
        self.assertFalse(report["scoped_claim_ready"])
        self.assertFalse(report["broad_surface_ready"])
        self.assertEqual(report["status"], "not_ready")
        for surface in report["surfaces"]:
            self.assertTrue(surface["structural_scoped_claim_coverage_ready"])
            self.assertFalse(surface["empirical_distribution_ready"])
            self.assertIn(
                "calibration:insufficient_observation_count",
                surface["scoped_claim_blockers"],
            )

    def test_rejected_capability_run_is_visible_and_globally_blocks_readiness(self):
        for rejected in (
            _legacy_standalone_capability_run(),
            {
                "artifact_kind": "capability_run",
                "capability_run_id": "malformed",
                "_source": "/Users/example/private/capability_run.json",
            },
        ):
            with self.subTest(capability_run_id=rejected["capability_run_id"]):
                catalog = load_capability_catalog()
                documents = _calibrated_documents(catalog)
                documents.append(rejected)

                report = audit_benchmark_readiness(documents, catalog)

                self.assertEqual(report["rejected_capability_run_count"], 1)
                self.assertEqual(report["calibration_observation_count"], 60)
                self.assertFalse(report["scoped_claim_ready"])
                quarantined = report["rejected_capability_runs"][0]
                self.assertEqual(quarantined["admission_status"], "rejected")
                self.assertNotIn("source", quarantined)
                self.assertNotIn("score", quarantined)
                self.assertNotIn("task_count", quarantined)
                for surface in report["surfaces"]:
                    self.assertIn(
                        "calibration:capability_run_admission_rejected",
                        surface["scoped_claim_blockers"],
                    )

    def test_valid_current_standalone_capability_run_is_admitted(self):
        catalog = load_capability_catalog()
        documents = _standalone_component_documents(
            "local_assistant_capability",
            "stateful_tool_loop_diagnostic_v1",
        )

        report = audit_benchmark_readiness(documents, catalog)

        self.assertEqual(report["rejected_capability_run_count"], 0)
        self.assertEqual(report["calibration_observation_count"], 20)

    def test_empirical_headroom_cannot_override_catalog_breadth_gaps(self):
        catalog = load_capability_catalog()
        documents = _calibrated_documents(catalog)

        report = audit_benchmark_readiness(documents, catalog)

        self.assertTrue(report["scoped_claim_ready"])
        self.assertFalse(report["broad_surface_ready"])
        self.assertEqual(report["status"], "scoped_claim_ready")
        assistant = _surface(report, "local_assistant_capability")
        self.assertTrue(assistant["empirical_distribution_ready"])
        self.assertFalse(assistant["structural_broad_surface_coverage_ready"])
        self.assertEqual(assistant["scoped_claim_blockers"], [])
        self.assertIn(
            "catalog:missing_priority_facet:assistant_preference_quality",
            assistant["broad_surface_blockers"],
        )
        self.assertIn("corpus:priority_facet_unobserved:tool_use", assistant["broad_surface_blockers"])
        self.assertIn(
            "corpus:priority_facet_unobserved:stateful_tool_use",
            assistant["broad_surface_blockers"],
        )

    def test_structural_breadth_cannot_override_saturated_empirical_scores(self):
        catalog = _structurally_broad_catalog()
        documents = _calibrated_documents(catalog, saturated=True)

        report = audit_benchmark_readiness(documents, catalog)

        self.assertFalse(report["scoped_claim_ready"])
        self.assertFalse(report["broad_surface_ready"])
        for surface in report["surfaces"]:
            self.assertTrue(surface["structural_broad_surface_coverage_ready"])
            self.assertFalse(surface["empirical_distribution_ready"])
            self.assertTrue(
                any(
                    "ceiling" in item or "headroom" in item
                    for item in surface["scoped_claim_blockers"]
                )
            )

    def test_invalid_catalog_metadata_blocks_readiness_even_with_good_scores(self):
        catalog = _structurally_broad_catalog()
        assistant = next(
            item
            for item in catalog["surface_score_policies"]
            if item["surface_id"] == "local_assistant_capability"
        )
        assistant["representativeness_policy"]["supporting_check_ids"].remove("ifeval")

        report = audit_benchmark_readiness(_calibrated_documents(catalog), catalog)

        self.assertFalse(report["catalog_metadata_valid"])
        self.assertFalse(report["scoped_claim_ready"])
        self.assertTrue(any("omits weighted checks" in item for item in report["catalog_metadata_errors"]))
        self.assertTrue(
            any(
                item.startswith("catalog_metadata:")
                for item in _surface(report, "local_assistant_capability")["scoped_claim_blockers"]
            )
        )

    def test_invalid_native_tier_coverage_blocks_claim_readiness(self):
        catalog = _structurally_broad_catalog()
        catalog["tier_sampling_policies"]["stateful_tool_loop_diagnostic_v1"][
            "tier_coverage_requirements"
        ]["canary"]["variant"]["required_values"].append("missing_variant")

        report = audit_benchmark_readiness(_calibrated_documents(catalog), catalog)

        self.assertFalse(report["catalog_metadata_valid"])
        self.assertFalse(report["catalog_tier_sampling_valid"])
        self.assertFalse(report["scoped_claim_ready"])
        self.assertIn(
            "stateful_tool_loop_diagnostic_v1:tier_coverage_missing_required_values:canary:variant",
            report["catalog_tier_sampling_errors"],
        )
        self.assertTrue(
            any(
                item.startswith("catalog_metadata:tier_sampling:")
                for item in _surface(
                    report, "local_assistant_capability"
                )["scoped_claim_blockers"]
            )
        )

    def test_broad_readiness_requires_both_structural_and_empirical_gates(self):
        catalog = _structurally_broad_catalog()

        report = audit_benchmark_readiness(_calibrated_documents(catalog), catalog)

        self.assertTrue(report["scoped_claim_ready"])
        self.assertTrue(report["broad_surface_ready"])
        self.assertEqual(report["status"], "broad_surface_ready")
        self.assertTrue(all(item["status"] == "broad_surface_ready" for item in report["surfaces"]))
        self.assertTrue(all(item["broad_surface_blockers"] == [] for item in report["surfaces"]))

    def test_composite_calibration_cannot_substitute_for_unobserved_priority_facet(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()

        report = audit_benchmark_readiness(_calibrated_documents(catalog), catalog)

        assistant = _surface(report, "local_assistant_capability")
        self.assertTrue(assistant["structural_broad_surface_coverage_ready"])
        self.assertTrue(assistant["empirical_distribution_ready"])
        self.assertFalse(assistant["empirical_priority_facet_coverage_ready"])
        self.assertFalse(assistant["broad_surface_ready"])
        self.assertIn(
            "corpus:priority_facet_unobserved:multi_turn_state_retention",
            assistant["broad_surface_blockers"],
        )
        facet = _facet(assistant, "multi_turn_state_retention")
        self.assertEqual(facet["status"], "unobserved")
        self.assertEqual(facet["checks"][0]["observation_count"], 0)

    def test_representative_diagnostic_observations_can_clear_priority_facet_gate(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _calibrated_documents(catalog)
        _add_component_observations(
            documents,
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        self.assertTrue(assistant["empirical_priority_facet_coverage_ready"])
        self.assertTrue(assistant["broad_surface_ready"])
        facet = _facet(assistant, "multi_turn_state_retention")
        self.assertEqual(facet["status"], "ready")
        self.assertEqual(facet["checks"][0]["observation_count"], 20)
        self.assertEqual(facet["checks"][0]["model_family_count"], 5)
        self.assertEqual(
            facet["checks"][0]["independently_replicated_setup_count"],
            10,
        )

    def test_priority_facet_gate_detects_empirical_suite_saturation(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _calibrated_documents(catalog)
        _add_component_observations(
            documents,
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
            score=1.0,
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        self.assertTrue(assistant["scoped_claim_ready"])
        self.assertFalse(assistant["broad_surface_ready"])
        self.assertIn(
            "corpus:priority_facet_saturation_risk:multi_turn_state_retention",
            assistant["broad_surface_blockers"],
        )
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertEqual(check["status"], "saturation_risk")
        self.assertEqual(check["suite_ceiling_fraction"], 1.0)
        self.assertEqual(check["headroom_to_suite_ceiling"], 0.0)

    def test_representative_outcome_slice_saturation_blocks_priority_facet(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()
        documents = _stateful_component_documents(saturated_slice="noop")

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "stateful_tool_use")["checks"][0]
        self.assertEqual(check["status"], "saturation_risk")
        self.assertFalse(check["ready"])
        self.assertIn("required_slice_saturation_risk:noop", check["blockers"])
        self.assertEqual(check["suite_ceiling_fraction"], 0.0)
        self.assertEqual(
            check["required_slice_metrics"]["noop"]["suite_ceiling_fraction"],
            1.0,
        )
        self.assertEqual(
            check["required_slice_metrics"]["noop"]["headroom_to_suite_ceiling"],
            0.0,
        )

    def test_one_perfect_outcome_observation_is_insufficient_not_saturated(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()

        report = audit_benchmark_readiness(
            _stateful_component_documents(saturated_slice="noop")[:1],
            catalog,
        )

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "stateful_tool_use")["checks"][0]
        self.assertEqual(check["status"], "insufficient_evidence")
        self.assertNotIn(
            "corpus:priority_facet_saturation_risk:stateful_tool_use",
            assistant["broad_surface_blockers"],
        )
        self.assertEqual(
            check["required_slice_metrics"]["noop"]["status"],
            "insufficient_evidence",
        )

    def test_representative_non_saturated_outcome_slices_clear_gate(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()

        report = audit_benchmark_readiness(
            _stateful_component_documents(),
            catalog,
        )

        check = _facet(
            _surface(report, "local_assistant_capability"),
            "stateful_tool_use",
        )["checks"][0]
        self.assertEqual(check["status"], "ready")
        self.assertTrue(check["ready"])
        self.assertEqual(
            set(check["required_slice_metrics"]),
            {"success", "blocked", "noop"},
        )
        self.assertTrue(
            all(item["ready"] for item in check["required_slice_metrics"].values())
        )

    def test_undersized_standalone_runs_are_observed_but_cannot_clear_gate(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()
        documents = _stateful_component_documents()
        for document in documents:
            _replace_scored_tasks(document, 8)

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "stateful_tool_use")["checks"][0]
        self.assertEqual(check["status"], "insufficient_evidence")
        self.assertFalse(check["ready"])
        self.assertEqual(check["minimum_task_count"], 16)
        self.assertEqual(check["observation_count"], 0)
        self.assertEqual(check["observed_evidence_count"], 20)
        self.assertEqual(check["observed_standalone_capability_run_count"], 20)
        self.assertEqual(
            check["excluded_standalone_below_minimum_task_count"],
            20,
        )
        self.assertEqual(check["maximum_observed_standalone_task_count"], 8)
        self.assertEqual(
            check["undersized_standalone_evidence_cohorts"],
            [
                {
                    "evidence_cohort": (
                        "standalone:benchmark:stateful_tool_loop_diagnostic_v1:fixture-v1"
                    ),
                    "observation_count": 20,
                    "minimum_observed_task_count": 8,
                    "maximum_observed_task_count": 8,
                }
            ],
        )
        self.assertIn("standalone_task_count_below_minimum", check["blockers"])
        self.assertIn(
            "corpus:priority_facet_evidence_insufficient:stateful_tool_use",
            assistant["broad_surface_blockers"],
        )
        self.assertNotIn(
            "corpus:priority_facet_unobserved:stateful_tool_use",
            assistant["broad_surface_blockers"],
        )

    def test_exact_minimum_standalone_task_count_can_clear_gate(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()
        documents = _stateful_component_documents()
        for document in documents:
            _replace_scored_tasks(document, 16)

        report = audit_benchmark_readiness(documents, catalog)

        check = _facet(
            _surface(report, "local_assistant_capability"),
            "stateful_tool_use",
        )["checks"][0]
        self.assertEqual(check["status"], "ready")
        self.assertTrue(check["ready"])
        self.assertEqual(check["minimum_task_count"], 16)
        self.assertEqual(check["observation_count"], 20)
        self.assertEqual(
            check["excluded_standalone_below_minimum_task_count"],
            0,
        )
        self.assertEqual(check["maximum_observed_standalone_task_count"], 16)
        self.assertEqual(check["undersized_standalone_evidence_cohorts"], [])

    def test_underfilled_outcome_slice_cannot_clear_gate(self):
        catalog = _structurally_broad_catalog_with_stateful_diagnostic()
        documents = _stateful_component_documents()
        for document in documents:
            document["summary"]["variant_metrics"]["noop"]["total_count"] = 3

        report = audit_benchmark_readiness(documents, catalog)

        check = _facet(
            _surface(report, "local_assistant_capability"),
            "stateful_tool_use",
        )["checks"][0]
        self.assertEqual(check["status"], "insufficient_evidence")
        self.assertIn("required_slice_unobserved:noop", check["blockers"])
        self.assertEqual(
            check["required_slice_metrics"]["noop"]["observation_count"],
            0,
        )

    def test_self_asserted_evidence_groups_do_not_count_as_independent_repeats(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _calibrated_documents(catalog)
        _add_component_observations(
            documents,
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
        )
        for document in documents:
            if document["capability"]["capability_score_details"]["surface_id"] == (
                "local_assistant_capability"
            ):
                document["evidence_group_provenance"] = "self_asserted"

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertFalse(assistant["broad_surface_ready"])
        self.assertEqual(check["independently_replicated_setup_count"], 0)
        self.assertIn("insufficient_independently_replicated_setups", check["blockers"])

    def test_standalone_diagnostic_runs_establish_only_their_declared_facet(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _standalone_component_documents(
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertFalse(assistant["empirical_distribution_ready"])
        self.assertFalse(assistant["scoped_claim_ready"])
        self.assertEqual(check["status"], "ready")
        self.assertEqual(check["observation_count"], 20)
        self.assertEqual(check["score_ready_composite_observation_count"], 0)
        self.assertEqual(check["standalone_capability_run_observation_count"], 20)
        self.assertEqual(check["independently_replicated_setup_count"], 10)
        self.assertEqual(check["minimum_task_count"], 0)
        self.assertEqual(check["excluded_standalone_below_minimum_task_count"], 0)

    def test_standalone_diagnostic_runs_can_complete_broad_facet_evidence(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _calibrated_documents(catalog)
        documents.extend(
            _standalone_component_documents(
                "local_assistant_capability",
                "multiturn_chat_memory_v1",
            )
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertTrue(assistant["empirical_distribution_ready"])
        self.assertTrue(assistant["empirical_priority_facet_coverage_ready"])
        self.assertTrue(assistant["broad_surface_ready"])
        self.assertEqual(check["standalone_capability_run_observation_count"], 20)

    def test_duplicate_standalone_and_composite_views_do_not_inflate_facets(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _calibrated_documents(catalog)
        _add_component_observations(
            documents,
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
        )
        documents.extend(
            _standalone_component_documents(
                "local_assistant_capability",
                "multiturn_chat_memory_v1",
            )
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertTrue(assistant["broad_surface_ready"])
        self.assertEqual(check["observation_count"], 20)
        self.assertEqual(check["score_ready_composite_observation_count"], 20)
        self.assertEqual(check["standalone_capability_run_observation_count"], 0)
        self.assertEqual(check["duplicate_view_count"], 0)
        self.assertEqual(check["unpooled_alternate_observation_count"], 20)
        self.assertEqual(len(check["evidence_cohorts"]), 2)

    def test_standalone_fixture_revisions_never_pool_to_clear_a_gate(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _standalone_component_documents(
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
            fixture_revision=lambda index: "fixture-v%d" % (index % 4),
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertFalse(check["ready"])
        self.assertEqual(check["observation_count"], 5)
        self.assertEqual(len(check["evidence_cohorts"]), 4)
        self.assertEqual(
            sum(item["observation_count"] for item in check["evidence_cohorts"]),
            20,
        )
        self.assertEqual(check["unpooled_alternate_observation_count"], 15)
        self.assertIn("insufficient_observations", check["blockers"])

    def test_standalone_evidence_cannot_cross_score_surfaces(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _standalone_component_documents(
            "local_coding_capability",
            "multiturn_chat_memory_v1",
        )

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertFalse(check["ready"])
        self.assertEqual(check["status"], "unobserved")
        self.assertEqual(check["observation_count"], 0)
        self.assertEqual(check["evidence_cohorts"], [])

    def test_out_of_range_standalone_scores_cannot_establish_headroom(self):
        catalog = _structurally_broad_catalog_with_assistant_diagnostic()
        documents = _standalone_component_documents(
            "local_assistant_capability",
            "multiturn_chat_memory_v1",
        )
        for document in documents:
            document["summary"]["score"] = -0.1

        report = audit_benchmark_readiness(documents, catalog)

        assistant = _surface(report, "local_assistant_capability")
        check = _facet(assistant, "multi_turn_state_retention")["checks"][0]
        self.assertFalse(check["ready"])
        self.assertEqual(check["status"], "unobserved")
        self.assertEqual(check["observation_count"], 0)

    def test_surface_filter_keeps_readiness_scope_explicit(self):
        catalog = _structurally_broad_catalog()

        report = audit_benchmark_readiness(
            _calibrated_documents(catalog),
            catalog,
            surface_id="local_reasoning_capability",
        )

        self.assertEqual(len(report["surfaces"]), 1)
        self.assertEqual(report["surfaces"][0]["surface_id"], "local_reasoning_capability")
        self.assertTrue(report["broad_surface_ready"])


def _surface(report, surface_id):
    return next(item for item in report["surfaces"] if item["surface_id"] == surface_id)


def _facet(surface, facet):
    return next(
        item
        for item in surface["empirical_priority_facet_evidence"]["facets"]
        if item["facet"] == facet
    )


def _structurally_broad_catalog():
    catalog = deepcopy(load_capability_catalog())
    checks = {item["check_id"]: item for item in catalog["checks"]}
    for score_policy in catalog["surface_score_policies"]:
        representativeness = score_policy["representativeness_policy"]
        representativeness["priority_facets"] = list(representativeness["scoped_claim_facets"])
        representativeness["planned_check_ids"] = []
        representativeness["minimum_refreshable_priority_facets"] = 0
        headline_ids = [
            check_id
            for check_id in representativeness["supporting_check_ids"]
            if float(checks[check_id].get("primary_score_weight") or 0.0) > 0.0
        ]
        representativeness["supporting_check_ids"] = headline_ids
        for check_id in headline_ids:
            checks[check_id]["discrimination_status"] = "calibrated_headroom"
            checks[check_id].pop("saturation_evidence", None)
    return catalog


def _structurally_broad_catalog_with_assistant_diagnostic():
    catalog = _structurally_broad_catalog()
    checks = {item["check_id"]: item for item in catalog["checks"]}
    assistant = next(
        item
        for item in catalog["surface_score_policies"]
        if item["surface_id"] == "local_assistant_capability"
    )
    representativeness = assistant["representativeness_policy"]
    representativeness["priority_facets"].append("multi_turn_state_retention")
    representativeness["supporting_check_ids"].append("multiturn_chat_memory_v1")
    checks["multiturn_chat_memory_v1"]["discrimination_status"] = "calibrated_headroom"
    checks["multiturn_chat_memory_v1"].pop("saturation_evidence", None)
    return catalog


def _structurally_broad_catalog_with_stateful_diagnostic():
    catalog = _structurally_broad_catalog()
    checks = {item["check_id"]: item for item in catalog["checks"]}
    assistant = next(
        item
        for item in catalog["surface_score_policies"]
        if item["surface_id"] == "local_assistant_capability"
    )
    representativeness = assistant["representativeness_policy"]
    representativeness["priority_facets"].append("stateful_tool_use")
    representativeness["supporting_check_ids"].append(
        "stateful_tool_loop_diagnostic_v1"
    )
    checks["stateful_tool_loop_diagnostic_v1"]["discrimination_status"] = (
        "calibrated_headroom"
    )
    checks["stateful_tool_loop_diagnostic_v1"].pop("saturation_evidence", None)
    return catalog


def _add_component_observations(documents, surface_id, check_id, score=None):
    for index, document in enumerate(documents):
        details = document["capability"]["capability_score_details"]
        if details["surface_id"] != surface_id:
            continue
        document["capability"]["capability_component_reports"].append(
            {
                "benchmark_id": check_id,
                "status": "completed",
                "component_score": score if score is not None else 0.2 + index / 100.0,
            }
        )


def _standalone_component_documents(surface_id, check_id, fixture_revision="fixture-v1"):
    bands = ("1B", "4B", "9B")
    documents = []
    for index in range(20):
        tasks = _scored_capability_tasks(check_id, 8)
        revision = fixture_revision(index) if callable(fixture_revision) else fixture_revision
        documents.append({
            "artifact_spec_version": "0.1.1",
            "artifact_kind": "capability_run",
            "capability_run_id": "%s-standalone-%d" % (surface_id, index),
            "created_at": "2026-08-19T12:00:00Z",
            "runner": {"name": "infergrade-runner", "version": "test"},
            "protocol": {
                "task_family": "readiness_fixture",
                "task_version": check_id,
                "fixture_revision": revision,
                "scorer_type": "exact_match",
                "scoring_policy": "readiness_fixture_policy",
                "repetitions": 1,
                "selection_digest_algorithm": SORTED_JSON_STRING_ARRAY_SHA256_V1,
                "selection_sha256": selection_digest(
                    [task["task_id"] for task in tasks],
                    SORTED_JSON_STRING_ARRAY_SHA256_V1,
                ),
                "case_count": len(tasks),
            },
            "summary": {"score": 0.2 + index / 100.0, "state": "scored"},
            "tasks": tasks,
            "subject": {
                "model": {
                    "model": "models/%s-%d" % (surface_id, index % 10),
                    "model_family": "family-%d" % (index % 5),
                    "parameter_scale": bands[index % len(bands)],
                    "quantization_scheme": "q4_k_m",
                },
                "runtime": {"backend": "llama.cpp"},
                "hardware": {"source": "test"},
            },
            "evidence": {
                "lane": "decision",
                "surface": surface_id,
                "grade": "thin_local_sample",
                "experimental": True,
                "confidence_label": "thin_local_sample",
                "evidence_group_id": "group-%d" % (index // 10),
                "evidence_group_provenance": "trusted_corpus_operator_v1",
            },
            "claim_boundary": {
                "supported_claims": ["Pinned standalone fixture evidence."],
                "unsupported_claims": ["Not a global model ranking."],
            },
            "artifacts": {
                "manifest": "capability_run.json",
                "raw_outputs": [],
                "scoring_outputs": [],
            },
        })
    return documents


def _legacy_standalone_capability_run():
    document = deepcopy(
        _standalone_component_documents(
            "local_assistant_capability",
            "stateful_tool_loop_diagnostic_v1",
        )[0]
    )
    document["artifact_spec_version"] = "0.1.0"
    document["_source"] = "/Users/example/private/legacy-capability-run.json"
    for field in ("selection_digest_algorithm", "selection_sha256", "case_count"):
        document["protocol"].pop(field)
    return document


def _scored_capability_tasks(check_id, count):
    return [
        {
            "task_id": "%s_%d" % (check_id, index),
            "task_family": "readiness_fixture",
            "state": "scored",
            "score": 1.0,
            "scorer_type": "exact_match",
            "scoring_policy": "readiness_fixture_policy",
            "output_artifact": None,
        }
        for index in range(count)
    ]


def _replace_scored_tasks(document, count):
    check_id = document["protocol"]["task_version"]
    document["tasks"] = _scored_capability_tasks(check_id, count)
    document["protocol"]["case_count"] = count
    document["protocol"]["selection_sha256"] = selection_digest(
        [task["task_id"] for task in document["tasks"]],
        SORTED_JSON_STRING_ARRAY_SHA256_V1,
    )


def _stateful_component_documents(saturated_slice=None):
    documents = _standalone_component_documents(
        "local_assistant_capability",
        "stateful_tool_loop_diagnostic_v1",
    )
    base_scores = {
        "success": (0.5, 0.625, 0.75, 0.875),
        "blocked": (0.375, 0.5, 0.625, 0.75),
        "noop": (0.25, 0.375, 0.5, 0.625),
    }
    for index, document in enumerate(documents):
        _replace_scored_tasks(document, 24)
        document["summary"]["variant_metrics"] = {}
        for slice_id, scores in base_scores.items():
            score = 1.0 if slice_id == saturated_slice else scores[index % len(scores)]
            document["summary"]["variant_metrics"][slice_id] = {
                "correct_count": round(score * 8),
                "total_count": 8,
                "trajectory_success_rate": score,
            }
    return documents


def _calibrated_documents(catalog, saturated=False):
    documents = []
    checks = {item["check_id"]: item for item in catalog["checks"]}
    bands = ("1B", "4B", "9B")
    for score_policy in catalog["surface_score_policies"]:
        score_version = score_policy["score_version"]
        surface_id = score_policy["surface_id"]
        supporting = score_policy["representativeness_policy"]["supporting_check_ids"]
        headline_ids = [
            check_id
            for check_id in supporting
            if float(checks[check_id].get("primary_score_weight") or 0.0) > 0.0
        ]
        score_policy["calibration_policy"]["minimum_current_generation_fraction"] = 0.0
        score_policy["calibration_policy"]["minimum_headroom_challenge_observations"] = 0
        score_policy["calibration_policy"]["minimum_headroom_challenge_model_families"] = 0
        score_policy["calibration_policy"][
            "minimum_headroom_challenge_independently_replicated_setups"
        ] = 0
        for index in range(20):
            score = 1.0 if saturated else 0.2 + index / 100.0
            documents.append(
                {
                    "result_id": "%s-%d" % (surface_id, index),
                    "model_family": "family-%d" % (index % 5),
                    "parameter_scale": bands[index % len(bands)],
                    "model_id": "models/%s-%d" % (surface_id, index % 10),
                    "evidence_group_id": "group-%d" % (index // 10),
                    "evidence_group_provenance": "trusted_corpus_operator_v1",
                    "quantization_scheme": "q4_k_m",
                    "capability": {
                        "capability_score_details": {
                            "score_version": score_version,
                            "surface_id": surface_id,
                            "score_ready": True,
                            "raw_attainment": score,
                        },
                        "capability_component_reports": [
                            {
                                "benchmark_id": check_id,
                                "status": "completed",
                                "component_score": score,
                            }
                            for check_id in headline_ids
                        ],
                        # Real records carry each benchmark's summary; EvalPlus composite
                        # cohorts now require its scorer policy (C23).
                        "benchmark_results": {
                            check_id: {"status": "completed", "scoring_policy": "evalplus_pass_at_1_normalized_v2"}
                            for check_id in headline_ids
                            if check_id in ("evalplus_humaneval", "evalplus_mbpp")
                        },
                    },
                }
            )
    return documents


if __name__ == "__main__":
    unittest.main()
