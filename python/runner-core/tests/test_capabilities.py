import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, "python/runner-core/src")

from infergrade import __version__
from infergrade.answer_constraints import constraint_fields, GPQA, raw_constraint
from infergrade import capability_calibration
from infergrade.capability_scoring import score_for_use_case
from infergrade.capability_contract import (
    validate_capability_run_artifact,
    validate_current_capability_run_artifact,
    validate_capability_run_schema_artifact,
)
from infergrade.longbench_selection import (
    ARTIFACT_SPEC_VERSION as LONGBENCH_SELECTION_ARTIFACT_SPEC_VERSION,
    BENCHMARK_ID as LONGBENCH_SELECTION_BENCHMARK_ID,
    RECEIPT_ARTIFACT_KIND as LONGBENCH_SELECTION_RECEIPT_KIND,
    SELECTION_DIGEST_ALGORITHM as LONGBENCH_SELECTION_DIGEST_ALGORITHM,
    SELECTION_DIGEST_CONVENTION as LONGBENCH_SELECTION_DIGEST_CONVENTION,
    load_longbench_selection_manifest,
)
from infergrade.selection_identity import (
    SORTED_JSON_STRING_ARRAY_SHA256_V1,
    SORTED_UTF8_NEWLINE_SHA256_V1,
    selection_digest,
)
from infergrade.capabilities import (
    CapabilityCheckpointError,
    CAPABILITY_BENCHMARKS,
    _append_case_checkpoint,
    _case_checkpoint_path,
    _attach_primary_metric_uncertainty,
    _capability_container_command,
    _capability_container_policy,
    _case_benchmark_protocol_identity,
    _container_fixture_revision,
    _evaluate_benchmark,
    _evaluate_native_benchmark,
    _generate_predictions,
    _generation_prompt_for_case,
    _host_mount_path,
    _multiple_choice_artifact_claim_boundary,
    _multiple_choice_output_shape_gate,
    _normalize_evalplus_completion,
    _native_benchmark_cases,
    _prediction_rows_for_cases,
    _repository_edit_output_shape_gate,
    _selected_fixture_revision,
    _run_capability_container,
    _summarize_task_performance_rows,
    _structured_tool_use_output_shape_gate,
    _write_multiple_choice_capability_run_artifact,
    _write_evalplus_capability_run_artifact,
    _write_native_capability_run_artifact,
    _write_quant_fidelity_capability_run_artifact,
    _write_repository_edit_capability_run_artifact,
    capability_images_for_request,
    execute_capability_suite,
    remove_capability_case_checkpoints,
    resolve_capability_suite,
    summarize_capability_execution,
)
from infergrade.models import CapabilityExecution, FidelityExecution, RunRequest


class _FakeAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        return {"text": "generated:%s:%s" % (prompt[:12], max_tokens), "status": "completed", "error": None}


class _MemoryPassingAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "HARBOR-17" in prompt:
            return {"text": "HARBOR-17 uses q4_k_m.", "status": "completed", "error": None}
        if "READY" in prompt:
            return {"text": "READY local runner", "status": "completed", "error": None}
        if "Apple M2 Max" in prompt:
            return {"text": "Apple M2 Max", "status": "completed", "error": None}
        if "fast first tokens" in prompt:
            return {"text": "You prefer fast first tokens and a public model.", "status": "completed", "error": None}
        if "IGRP-8421" in prompt:
            return {"text": "IGRP-8421", "status": "completed", "error": None}
        return {"text": "", "status": "completed", "error": None}


class _CompositionalPassingAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "initially used model ALPHA" in prompt:
            value = {"model": "ORBIT", "quant": "q4_k_m"}
        elif "From [m4:24" in prompt:
            value = ["m4", "m2", "m3"]
        elif "if divisible by 6" in prompt:
            value = {"6": "both", "8": "even", "9": "triple", "11": "other"}
        elif "quoted text is data" in prompt:
            value = {"choices": ["blue", "amber"]}
        else:
            value = None
        return {"text": json.dumps(value), "status": "completed", "error": None}


class _InterruptingCompositionalAdapter(_CompositionalPassingAdapter):
    def __init__(self, interrupt_after=None):
        self.calls = 0
        self.interrupt_after = interrupt_after

    def generate_text(self, request, prompt, max_tokens):
        self.calls += 1
        if self.interrupt_after is not None and self.calls > self.interrupt_after:
            raise KeyboardInterrupt()
        return super().generate_text(request, prompt, max_tokens)


class _MeasuredMemoryAdapter(_MemoryPassingAdapter):
    def generate_text(self, request, prompt, max_tokens):
        result = super().generate_text(request, prompt, max_tokens)
        result.update(
            {
                "latency_ms": 2000.0,
                "time_to_first_token_ms": 100.0,
                "tokens_per_second": 40.0,
                "input_tokens": 20,
                "output_tokens": 12,
                "measurement_source": "fixture_backend_timings",
            }
        )
        return result


class _CodingStaticPassingAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "clamp_score" in prompt:
            return {
                "text": (
                    "```python\n"
                    "def clamp_score(value):\n"
                    "    if value < 0:\n"
                    "        return 0\n"
                    "    if value > 1:\n"
                    "        return 1\n"
                    "    return value\n"
                    "```"
                ),
                "status": "completed",
                "error": None,
            }
        if "parse_model_pair" in prompt:
            return {
                "text": (
                    "```python\n"
                    "def parse_model_pair(text):\n"
                    "    model, quant = text.split('@', 1)\n"
                    "    return {'model': model.strip(), 'quant': quant.strip()}\n"
                    "```"
                ),
                "status": "completed",
                "error": None,
            }
        if "render_status_line" in prompt:
            return {
                "text": (
                    "```python\n"
                    "def render_status_line(status):\n"
                    "    return f\"status={status['state']} model={status['model']}\"\n"
                    "```"
                ),
                "status": "completed",
                "error": None,
            }
        return {"text": "```python\npass\n```", "status": "completed", "error": None}


class _ReasoningPassingAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "Can a dax be red" in prompt:
            return {"text": "no", "status": "completed", "error": None}
        if "How many blue tokens" in prompt:
            return {"text": "7", "status": "completed", "error": None}
        if "A) less than" in prompt:
            return {"text": "B", "status": "completed", "error": None}
        return {"text": "", "status": "completed", "error": None}


class _ContextRetrievalPassingAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        import re

        key = re.search(r"IGCTX-[0-9]+-[A-Z]+-[0-9]+", prompt).group(0)
        return {
            "text": "Retrieved key: %s" % key,
            "status": "completed",
            "error": None,
            "input_tokens": len(prompt) // 4,
            "output_tokens": 8,
        }


class _ReasoningFormattedAnswerAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "Can a dax be red" in prompt:
            return {"text": "Answer: no.", "status": "completed", "error": None}
        if "How many blue tokens" in prompt:
            return {"text": "The answer is 7.", "status": "completed", "error": None}
        if "A) less than" in prompt:
            return {"text": "B) greater than", "status": "completed", "error": None}
        return {"text": "", "status": "completed", "error": None}


class _ReasoningAmbiguousAnswerAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "Can a dax be red" in prompt:
            return {"text": "No, not yes.", "status": "completed", "error": None}
        if "How many blue tokens" in prompt:
            return {"text": "Either 6 or 7.", "status": "completed", "error": None}
        if "A) less than" in prompt:
            return {"text": "A or B", "status": "completed", "error": None}
        return {"text": "", "status": "completed", "error": None}


class _MmluProAdapter(object):
    def generate_text(self, request, prompt, max_tokens):
        if "2 + 2" in prompt:
            return {"text": "D", "status": "completed", "error": None}
        return {"text": "A", "status": "completed", "error": None}


class CapabilityTests(unittest.TestCase):
    def test_binomial_primary_metric_uncertainty_is_explicit_for_small_samples(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_exact_answer_v1"]
        summary = {
            "status": "completed",
            "primary_metric": {"name": "exact_answer_accuracy", "value": 1 / 3},
            "metrics": {"correct_count": 1, "total_count": 3},
            "unscored_generation_failure_count": 0,
        }

        _attach_primary_metric_uncertainty(spec, summary)

        uncertainty = summary["primary_metric_uncertainty"]
        self.assertEqual(uncertainty["policy_id"], "binomial_score_uncertainty_v1")
        self.assertEqual(uncertainty["observation_count"], 3)
        self.assertEqual(uncertainty["success_count"], 1)
        self.assertEqual(uncertainty["lower_bound"], 0.061492)
        self.assertEqual(uncertainty["upper_bound"], 0.79234)
        self.assertEqual(uncertainty["population"], "scored_completed_outcomes")

    def test_binomial_uncertainty_omits_non_binomial_and_quarantined_scores(self):
        non_binomial = {"primary_metric": {"name": "perplexity", "value": 7.2}, "metrics": {}}
        _attach_primary_metric_uncertainty(
            CAPABILITY_BENCHMARKS["perplexity_reference_v1"], non_binomial
        )
        quarantined = {
            "primary_metric": {"name": "accuracy", "value": None},
            "metrics": {"correct_count": 0, "total_count": 25},
        }
        _attach_primary_metric_uncertainty(
            CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"], quarantined
        )

        self.assertNotIn("primary_metric_uncertainty", non_binomial)
        self.assertNotIn("primary_metric_uncertainty", quarantined)

    def test_binomial_uncertainty_fails_closed_when_counts_do_not_match_score(self):
        summary = {
            "primary_metric": {"name": "accuracy", "value": 0.75},
            "metrics": {"correct_count": 1, "total_count": 3},
        }

        _attach_primary_metric_uncertainty(
            CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"], summary
        )

        self.assertNotIn("primary_metric_uncertainty", summary)

    def test_longbench_reference_uses_task_level_score_uncertainty(self):
        summary = {
            "primary_metric": {"name": "accuracy", "value": 0.75},
            "metrics": {"correct_count": 9, "total_count": 12},
        }

        _attach_primary_metric_uncertainty(
            CAPABILITY_BENCHMARKS["longbench_v2_local_reference_v1"], summary
        )

        uncertainty = summary["primary_metric_uncertainty"]
        self.assertEqual(uncertainty["observation_unit"], "task")
        self.assertEqual(uncertainty["observation_count"], 12)
        self.assertLess(uncertainty["lower_bound"], 0.5)
        self.assertGreater(uncertainty["upper_bound"], 0.9)

    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="infergrade-capability-")

    def tearDown(self):
        shutil.rmtree(self.tempdir)

    def _assert_selection_provenance(self, path, case_ids, algorithm):
        with open(path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        protocol = artifact["protocol"]
        self.assertEqual(artifact["artifact_spec_version"], "0.1.1")
        self.assertEqual(protocol["case_count"], len(artifact["tasks"]))
        self.assertEqual(protocol["case_count"], len(case_ids))
        self.assertEqual(protocol["selection_digest_algorithm"], algorithm)
        self.assertEqual(protocol["selection_sha256"], selection_digest(case_ids, algorithm))
        self.assertEqual(validate_capability_run_artifact(artifact), [])

    def test_all_canonical_capability_run_writers_emit_loaded_selection_provenance(self):
        native_spec = CAPABILITY_BENCHMARKS["multiturn_chat_memory_v1"]
        native_cases = _native_benchmark_cases(native_spec)[:3]
        native_ids = [str(case["task_id"]) for case in native_cases]
        native_request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=[native_spec.benchmark_id],
            output_dir=self.tempdir,
            simulate=False,
        )
        native_path = _write_native_capability_run_artifact(
            native_request,
            native_spec,
            os.path.join(self.tempdir, "native"),
            native_cases,
            [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "generation_status": "completed",
                }
                for case in native_cases
            ],
            {
                "status": "completed",
                "primary_metric": {"name": "accuracy", "value": 1.0},
                "metrics": {
                    "passed_constraints": len(native_cases),
                    "total_constraints": len(native_cases),
                },
                "case_results": [
                    {"case_id": case["case_id"], "score": 1.0}
                    for case in native_cases
                ],
                "scoring_policy": "native_fixture_exact_match_v1",
            },
        )
        self._assert_selection_provenance(
            native_path, native_ids, SORTED_JSON_STRING_ARRAY_SHA256_V1
        )

        container_request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            output_dir=self.tempdir,
            simulate=False,
        )
        container_runtime = {
            "container_image": "fixture/image",
            "container_image_id": "sha256:fixture",
            "container_repo_digests": [],
        }

        multiple_spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        multiple_dir = os.path.join(self.tempdir, "multiple-choice")
        os.makedirs(multiple_dir)
        multiple_cases = [
            {"case_id": "mmlu/1", "task_id": "mmlu/1", "category": "math", "answer": "A"},
            {"case_id": "mmlu/2", "task_id": "mmlu/2", "category": "other", "answer": "B"},
        ]
        with open(os.path.join(multiple_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset_revision": "fixture-revision",
                    "sample_policy": "pinned_fixture_order_v1",
                    "category_count": 2,
                },
                handle,
            )
        multiple_path = _write_multiple_choice_capability_run_artifact(
            container_request,
            multiple_spec,
            multiple_dir,
            multiple_cases,
            [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "generation_status": "completed",
                }
                for case in multiple_cases
            ],
            {
                "status": "completed",
                "primary_metric": {"name": "accuracy", "value": 1.0},
                "metrics": {"correct_count": 2, "total_count": 2},
                "case_results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "expected": case["answer"],
                        "predicted": case["answer"],
                        "correct": True,
                    }
                    for case in multiple_cases
                ],
                "scoring_policy": "exact_multiple_choice_letter_accuracy_v4",
                "container_runtime": container_runtime,
            },
        )
        self._assert_selection_provenance(
            multiple_path,
            [case["task_id"] for case in multiple_cases],
            SORTED_UTF8_NEWLINE_SHA256_V1,
        )

        repository_spec = CAPABILITY_BENCHMARKS["repository_edit_smoke_v1"]
        repository_dir = os.path.join(self.tempdir, "repository-edit")
        os.makedirs(repository_dir)
        repository_cases = [
            {"case_id": "repo/1", "task_id": "repo/1", "category": "repair"},
            {"case_id": "repo/2", "task_id": "repo/2", "category": "repair"},
        ]
        with open(os.path.join(repository_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "fixture_revision": "fixture-revision",
                    "sample_policy": "pinned_fixture_order_v1",
                },
                handle,
            )
        repository_path = _write_repository_edit_capability_run_artifact(
            container_request,
            repository_spec,
            repository_dir,
            repository_cases,
            [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "generation_status": "completed",
                }
                for case in repository_cases
            ],
            {
                "status": "completed",
                "primary_metric": {"name": "task_success_rate", "value": 1.0},
                "metrics": {"passed_count": 2, "total_count": 2},
                "case_results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "score": 1.0,
                        "passed": True,
                    }
                    for case in repository_cases
                ],
                "scoring_policy": "repo_edit_task_success_v1",
                "container_runtime": container_runtime,
            },
        )
        self._assert_selection_provenance(
            repository_path,
            [case["task_id"] for case in repository_cases],
            SORTED_UTF8_NEWLINE_SHA256_V1,
        )

        evalplus_spec = CAPABILITY_BENCHMARKS["evalplus_humaneval"]
        evalplus_dir = os.path.join(self.tempdir, "evalplus")
        os.makedirs(evalplus_dir)
        evalplus_cases = [
            {"case_id": "HumanEval/0", "task_id": "HumanEval/0", "entry_point": "add"},
            {"case_id": "HumanEval/1", "task_id": "HumanEval/1", "entry_point": "sub"},
        ]
        with open(os.path.join(evalplus_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset": "humaneval",
                    "evalplus_revision": "fixture-revision",
                    "sample_policy": "pinned_fixture_order_v1",
                },
                handle,
            )
        evalplus_path = _write_evalplus_capability_run_artifact(
            container_request,
            evalplus_spec,
            evalplus_dir,
            evalplus_cases,
            [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "generation_status": "completed",
                    "completion": "def solution():\n    return 1",
                }
                for case in evalplus_cases
            ],
            {
                "status": "completed",
                "primary_metric": {"name": "pass_at_1_plus", "value": 1.0},
                "metrics": {"passed_count": 2, "failed_count": 0},
                "case_results": [
                    {
                        "case_id": case["case_id"],
                        "task_id": case["task_id"],
                        "passed": True,
                        "base_passed": True,
                        "plus_passed": True,
                    }
                    for case in evalplus_cases
                ],
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "container_runtime": container_runtime,
            },
        )
        self._assert_selection_provenance(
            evalplus_path,
            [case["task_id"] for case in evalplus_cases],
            SORTED_UTF8_NEWLINE_SHA256_V1,
        )

        fidelity = FidelityExecution(
            state="measured",
            metrics={
                "perplexity": {
                    "value": 7.0,
                    "corpus_id": "fixture-corpus",
                    "corpus_revision": "fixture-revision",
                    "protocol_id": "fixture-protocol",
                    "protocol_parameters": {"max_tokens": 128},
                }
            },
        )
        quant_summary = {
            "state": "scored",
            "primary_metric": {"name": "perplexity", "value": 7.0},
            "metrics": {"perplexity": 7.0},
            "corpus_id": "fixture-corpus",
            "corpus_revision": "fixture-revision",
            "protocol_id": "fixture-protocol",
            "protocol_parameters": {"max_tokens": 128},
            "comparability_key": "fixture-comparability",
        }
        quant_path = _write_quant_fidelity_capability_run_artifact(
            container_request,
            fidelity,
            quant_summary,
            os.path.join(self.tempdir, "quant"),
            {},
            {},
            {},
            "fixture-backend",
        )
        self._assert_selection_provenance(
            quant_path,
            ["perplexity_reference_v1"],
            SORTED_JSON_STRING_ARRAY_SHA256_V1,
        )

    def test_longbench_capability_run_rebinds_receipt_metadata_and_task_digest(self):
        spec = CAPABILITY_BENCHMARKS[LONGBENCH_SELECTION_BENCHMARK_ID]
        manifest = load_longbench_selection_manifest()
        rows = manifest["selection_projection"][:6]
        raw_ids = [row["_id"] for row in rows]
        task_ids = ["longbench_v2/%s" % raw_id for raw_id in raw_ids]
        benchmark_dir = os.path.join(self.tempdir, "longbench")
        os.makedirs(benchmark_dir)
        cases = [
            {
                "case_id": task_id,
                "task_id": task_id,
                "question_id": row["_id"],
                "category": row["domain"],
                "sub_domain": row["sub_domain"],
                "difficulty": row["difficulty"],
                "length": row["length"],
                "context_word_count": 20 + index,
                "nominal_context_bucket_tokens": 16384,
                "answer": "A",
            }
            for index, (row, task_id) in enumerate(zip(rows, task_ids))
        ]
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case) + "\n")
        raw_selection_sha256 = selection_digest(raw_ids, LONGBENCH_SELECTION_DIGEST_ALGORITHM)
        receipt = {
            "artifact_kind": LONGBENCH_SELECTION_RECEIPT_KIND,
            "artifact_spec_version": LONGBENCH_SELECTION_ARTIFACT_SPEC_VERSION,
            "benchmark_id": LONGBENCH_SELECTION_BENCHMARK_ID,
            "dataset": manifest["dataset"],
            "dataset_revision": manifest["dataset_revision"],
            "dataset_sha256": manifest["dataset_sha256"],
            "dataset_license": manifest["dataset_license"],
            "source_case_count": manifest["source_case_count"],
            "source_short_case_count": manifest["source_short_case_count"],
            "source_context_fit_case_count": manifest["source_context_fit_case_count"],
            "maximum_estimated_context_tokens": manifest["maximum_estimated_context_tokens"],
            "domain_count": manifest["domain_count"],
            "difficulty_count": manifest["difficulty_count"],
            "length_scope": manifest["length_scope"],
            "selection_policy": manifest["selection_policy"],
            "selection_digest_algorithm": LONGBENCH_SELECTION_DIGEST_ALGORITHM,
            "selection_digest_convention": LONGBENCH_SELECTION_DIGEST_CONVENTION,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "tier": "canary",
            "case_count": 6,
            "selected_ids": raw_ids,
            "prepared_ids": raw_ids,
            "selection_projection": rows,
            "selection_sha256": raw_selection_sha256,
        }
        with open(os.path.join(benchmark_dir, "selection_receipt.json"), "w", encoding="utf-8") as handle:
            json.dump(receipt, handle)
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "benchmark_id": LONGBENCH_SELECTION_BENCHMARK_ID,
                    "display_name": "LongBench v2 local reference",
                    "case_count": 6,
                    "category_count": 6,
                    "difficulty_count": 2,
                    "length_scope": "short",
                    "minimum_context_word_count": 20,
                    "maximum_context_word_count": 25,
                    "context_bucket_counts": {"16384": 6},
                    "dataset": manifest["dataset"],
                    "dataset_revision": manifest["dataset_revision"],
                    "dataset_sha256": manifest["dataset_sha256"],
                    "dataset_license": manifest["dataset_license"],
                    "snapshot_sha256": manifest["snapshot_sha256"],
                    "sample_policy": "short_domain_balanced_difficulty_mixed_6_v1",
                    "selection_digest_algorithm": LONGBENCH_SELECTION_DIGEST_ALGORITHM,
                    "selection_digest_convention": LONGBENCH_SELECTION_DIGEST_CONVENTION,
                    "selection_sha256": raw_selection_sha256,
                },
                handle,
            )
        predictions = [
            {
                "case_id": case["case_id"],
                "task_id": case["task_id"],
                "generation_status": "completed",
                "completion": "A",
            }
            for case in cases
        ]
        summary = {
            "status": "completed",
            "primary_metric": {"name": "accuracy", "value": 1.0},
            "metrics": {"correct_count": 6, "total_count": 6},
            "case_results": [
                {
                    "case_id": case["case_id"],
                    "task_id": case["task_id"],
                    "expected": "A",
                    "predicted": "A",
                    "correct": True,
                    "category": case["category"],
                    "sub_domain": case["sub_domain"],
                    "difficulty": case["difficulty"],
                    "length": case["length"],
                }
                for case in cases
            ],
            "scoring_policy": "exact_multiple_choice_letter_accuracy_v4",
            "container_runtime": {
                "container_image": "fixture/image",
                "container_image_id": "sha256:fixture",
                "container_repo_digests": [],
            },
        }
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=[LONGBENCH_SELECTION_BENCHMARK_ID],
            output_dir=self.tempdir,
            simulate=False,
        )
        path = _write_multiple_choice_capability_run_artifact(
            request, spec, benchmark_dir, cases, predictions, summary
        )
        with open(path, encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(validate_current_capability_run_artifact(artifact), [])
        self.assertEqual(artifact["protocol"]["benchmark_tier"], "canary")
        self.assertEqual(artifact["protocol"]["case_count"], 6)
        self.assertEqual(
            artifact["protocol"]["selection_sha256"],
            selection_digest(task_ids, SORTED_UTF8_NEWLINE_SHA256_V1),
        )
        self.assertNotEqual(artifact["protocol"]["selection_sha256"], raw_selection_sha256)
        self.assertIn("selection_receipt.json", artifact["artifacts"]["supporting_files"])
        wrong_tier = json.loads(json.dumps(artifact))
        wrong_tier["protocol"]["benchmark_tier"] = "standard"
        self.assertTrue(
            any("LongBench protocol.case_count must match the catalog tier" in error
                for error in validate_current_capability_run_artifact(wrong_tier))
        )
        wrong_digest = json.loads(json.dumps(artifact))
        wrong_digest["protocol"]["selection_sha256"] = raw_selection_sha256
        self.assertIn(
            "protocol.selection_sha256 must match task IDs",
            validate_current_capability_run_artifact(wrong_digest),
        )
        missing_receipt_pointer = json.loads(json.dumps(artifact))
        missing_receipt_pointer["artifacts"]["supporting_files"].remove("selection_receipt.json")
        missing_receipt_errors = validate_current_capability_run_artifact(missing_receipt_pointer)
        self.assertIn(
            "LongBench capability_run artifacts must include selection_receipt.json",
            missing_receipt_errors,
        )
        self.assertTrue(validate_capability_run_schema_artifact(missing_receipt_pointer))

        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), encoding="utf-8") as handle:
            tampered_metadata = json.load(handle)
        tampered_metadata["dataset_revision"] = "attacker-revision"
        tampered_metadata["unexpected"] = "SECRET"
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(tampered_metadata, handle)
        with self.assertRaises(ValueError) as raised:
            _write_multiple_choice_capability_run_artifact(
                request, spec, benchmark_dir, cases, predictions, summary
            )
        self.assertNotIn("SECRET", str(raised.exception))

    def test_longbench_receipt_verifies_before_generation(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=[LONGBENCH_SELECTION_BENCHMARK_ID],
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases") as prepare_mock:
            with mock.patch(
                "infergrade.capabilities._verify_longbench_selection_receipt",
                side_effect=ValueError("selection receipt rejected"),
            ) as verify_mock:
                with mock.patch("infergrade.capabilities._generate_predictions") as generate_mock:
                    execution = execute_capability_suite(_FakeAdapter(), request)

        prepare_mock.assert_called_once()
        verify_mock.assert_called_once()
        generate_mock.assert_not_called()
        self.assertEqual(
            execution.benchmark_results[LONGBENCH_SELECTION_BENCHMARK_ID]["status"],
            "failed",
        )
        self.assertIn(
            "selection receipt rejected",
            execution.benchmark_results[LONGBENCH_SELECTION_BENCHMARK_ID]["error"],
        )

    def test_prediction_rows_fail_closed_on_identity_drift_and_synthesize_abort_rows(self):
        cases = [
            {"case_id": "case-a", "task_id": "task-a"},
            {"case_id": "case-b", "task_id": "task-b"},
        ]

        rows = _prediction_rows_for_cases(cases, [{"case_id": "case-a"}])
        self.assertEqual(rows[0]["case_id"], "case-a")
        self.assertEqual(rows[0]["task_id"], "task-a")
        self.assertTrue(rows[1]["prediction_missing"])

        with self.assertRaisesRegex(ValueError, "duplicate canonical identity"):
            _prediction_rows_for_cases(
                [
                    {"case_id": "case-a", "task_id": "task-a"},
                    {"case_id": "case-b", "task_id": "task-a"},
                ],
                [],
            )

        with self.assertRaisesRegex(ValueError, "ambiguous identity aliases"):
            _prediction_rows_for_cases(
                [
                    {"case_id": "shared", "task_id": "task-a"},
                    {"case_id": "case-b", "task_id": "shared"},
                ],
                [],
            )

        with self.assertRaisesRegex(ValueError, "duplicate rows"):
            _prediction_rows_for_cases(
                cases,
                [{"case_id": "case-a"}, {"task_id": "task-a"}],
            )

        with self.assertRaisesRegex(ValueError, "foreign task_id"):
            _prediction_rows_for_cases(cases, [{"task_id": "foreign"}])

        with self.assertRaisesRegex(ValueError, "multiple loaded cases"):
            _prediction_rows_for_cases(
                cases,
                [{"case_id": "case-a", "task_id": "task-b"}],
            )

    def test_resolve_capability_suite_includes_benchmark_ids(self):
        suite = resolve_capability_suite("agentic_coding", "gold")
        self.assertEqual(suite["suite_id"], "coding_gold_v2")
        self.assertEqual(suite["benchmark_ids"], ["evalplus_humaneval", "evalplus_mbpp"])

    def test_assistant_standard_suite_replaces_saturated_memory_weight_with_compositional_check(self):
        suite = resolve_capability_suite("general_assistant", "standard")

        self.assertEqual(suite["suite_id"], "assistant_standard_v4")
        self.assertEqual(
            suite["benchmark_ids"],
            ["ifeval", "assistant_compositional_instruction_v2", "multiturn_chat_memory_v1"],
        )

    def test_execute_compositional_canary_scores_strict_json_without_docker(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_CompositionalPassingAdapter(), request)

        container_mock.assert_not_called()
        result = execution.benchmark_results["assistant_compositional_instruction_v2"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["primary_metric"], {"name": "structured_task_accuracy", "value": 1.0})
        self.assertEqual(result["metrics"]["correct_count"], 4)
        protocol_identity = result["protocol_identity"]
        self.assertEqual(protocol_identity["identity_version"], "benchmark_protocol_identity_v1")
        self.assertEqual(protocol_identity["benchmark_id"], "assistant_compositional_instruction_v2")
        self.assertEqual(len(protocol_identity["input_identity_sha256"]), 64)
        self.assertEqual(len(protocol_identity["scoring_identity_sha256"]), 64)
        self.assertEqual(len(protocol_identity["generation_identity_sha256"]), 64)
        self.assertEqual(len(protocol_identity["fingerprint_sha256"]), 64)
        capability = summarize_capability_execution(request, execution)
        aggregate_identity = capability["benchmark_protocol_identity"]
        self.assertEqual(aggregate_identity["status"], "complete")
        self.assertEqual(
            aggregate_identity["check_fingerprints"]["assistant_compositional_instruction_v2"],
            protocol_identity["fingerprint_sha256"],
        )
        self.assertEqual(len(aggregate_identity["fingerprint_sha256"]), 64)
        artifact_path = execution.artifacts["assistant_compositional_instruction_v2"]["capability_run_path"]
        with open(artifact_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["protocol"]["scorer_type"], "strict_json_equality")
        self.assertEqual(artifact["protocol"]["scoring_policy"], "strict_json_equality_v1")
        self.assertIn("not psychometrically calibrated", artifact["claim_boundary"]["unsupported_claims"][1])

    def test_protocol_identity_changes_with_observed_generation_transform(self):
        spec = CAPABILITY_BENCHMARKS["assistant_compositional_instruction_v2"]
        cases = _native_benchmark_cases(spec)[:1]
        summary = {"scoring_policy": "strict_json_equality_v1"}
        selection_check = {
            "score_policy_id": "assistant_compositional_strict_json_v2",
            "execution_pattern": "interactive_case_generation",
        }
        base_prediction = {
            "generation_preset_id": "deterministic_direct_answer_v1",
            "generation_prompt_transform": {
                "id": "mistral3_chat_template_direct_answer_v1",
                "generation_constraint": "gpqa_choice_a_d_grammar_v1",
            },
        }

        constrained = _case_benchmark_protocol_identity(
            spec,
            cases,
            [base_prediction],
            summary,
            selection_check,
        )
        raw_cli = _case_benchmark_protocol_identity(
            spec,
            cases,
            [{**base_prediction, "generation_prompt_transform": {"id": "raw_cli_v1"}}],
            summary,
            selection_check,
        )

        self.assertNotEqual(
            constrained["generation_identity_sha256"],
            raw_cli["generation_identity_sha256"],
        )
        self.assertNotEqual(
            constrained["fingerprint_sha256"],
            raw_cli["fingerprint_sha256"],
        )

    def test_ifeval_protocol_identity_includes_host_output_shape_policy(self):
        spec = CAPABILITY_BENCHMARKS["ifeval"]
        cases = [{"case_id": "ifeval/1", "prompt": "Follow this instruction."}]
        summary = {
            "container_runtime": {"container_image_id": "sha256:fixture"},
        }
        selection_check = {
            "score_policy_id": "instruction_following_primary_accuracy_v1",
            "execution_pattern": "fast_capability_microcheck",
        }

        with mock.patch("infergrade.capabilities._benchmark_protocol_identity", return_value={}) as identity_mock:
            _case_benchmark_protocol_identity(
                spec,
                cases,
                [{"generation_preset_id": "deterministic_direct_answer_v1"}],
                summary,
                selection_check,
            )

        scoring_identity = identity_mock.call_args.kwargs["scoring_identity"]
        self.assertEqual(
            scoring_identity["output_shape_policy_id"],
            "visible_response_output_shape_gate_v1",
        )

    def test_raw_constraint_request_separates_protocol_and_checkpoint(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_exact_answer_v1"]
        cases = _native_benchmark_cases(spec)[:2]
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary",
                             use_case="reasoning", output_dir=self.tempdir, simulate=False)
        path = "llama_cpp_raw_completion_grammar_v1"
        adapter = mock.Mock()
        adapter.native_raw_constraint_protocol.return_value = None
        adapter.generate_text.return_value = {"text": "no"}
        old = _generate_predictions(adapter, request, spec, cases)
        self.assertNotIn("constraint_protocol", adapter.generate_text.call_args.kwargs)
        request.resume = True
        adapter.native_raw_constraint_protocol.return_value = path
        with self.assertRaisesRegex(ValueError, "refusing unsafe reuse"):
            _generate_predictions(adapter, request, spec, cases)
        request.resume = False
        def answer(**kwargs):
            return {"text": "no", "generation_constraint_path": path,
                    **constraint_fields(kwargs["answer_constraint"])}

        adapter.generate_text.side_effect = answer
        fresh = _generate_predictions(adapter, request, spec, cases)
        self.assertEqual(adapter.generate_text.call_args.kwargs["constraint_protocol"], path)
        self.assertEqual([p["generation_constraint_path"] for p in fresh], [path, path])
        request.resume = True
        adapter.generate_text.reset_mock()
        self.assertEqual(_generate_predictions(adapter, request, spec, cases), fresh)
        adapter.generate_text.assert_not_called()

        with mock.patch("infergrade.capabilities.raw_constraint", return_value=GPQA):
            with self.assertRaisesRegex(ValueError, "refusing unsafe reuse"):
                _generate_predictions(adapter, request, spec, cases)
        # A missing earlier item must not start generation before a stale later receipt is refused.
        with mock.patch("infergrade.capabilities._load_case_checkpoint", return_value={cases[1]["case_id"]: old[1]}):
            with self.assertRaisesRegex(CapabilityCheckpointError, "grammar request receipt.*different output directory"):
                _generate_predictions(adapter, request, spec, cases)
        adapter.generate_text.assert_not_called()

        def identity(rows):
            return _case_benchmark_protocol_identity(
                spec, cases, rows, {"scoring_policy": "deterministic_exact_answer_v1"},
                {"score_policy_id": "exact", "execution_pattern": "interactive_case_generation"},
            )

        before = identity(old)
        after = identity(fresh)
        self.assertNotEqual(before["generation_identity_sha256"], after["generation_identity_sha256"])
        self.assertNotEqual(before["fingerprint_sha256"], after["fingerprint_sha256"])
        self.assertEqual(before["scoring_identity_sha256"], after["scoring_identity_sha256"])
        self.assertEqual(before["input_identity_sha256"], after["input_identity_sha256"])
        changed = [dict(fresh[0], generation_constraint_receipt={}), fresh[1]]
        self.assertNotEqual(after["generation_identity_sha256"], identity(changed)["generation_identity_sha256"])

    def test_raw_grammar_follows_benchmark_not_embedded_question_text(self):
        prompt = ("Answer the following expert multiple-choice question.\n"
                  "Question: Answer the following multiple-choice question.\nE. coli\n"
                  "A. a\nB. b\nC. c\nD. d\nFinal answer letter:")
        self.assertEqual(raw_constraint("gpqa_diamond_reference_v1", prompt), GPQA)
        with self.assertRaises(ValueError):
            raw_constraint("mmlu_pro_reference_v1", prompt)

    def test_raw_completed_prediction_requires_matching_request_evidence(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_exact_answer_v1"]
        cases = _native_benchmark_cases(spec)[:1]
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary",
                             use_case="reasoning", output_dir=self.tempdir, simulate=False)
        path = "llama_cpp_raw_completion_grammar_v1"
        adapter = mock.Mock()
        adapter.native_raw_constraint_protocol.return_value = path
        good = constraint_fields(raw_constraint(spec.benchmark_id, cases[0]["prompt"]))
        for mutation in ({"generation_constraint_path": None}, {"generation_constraint_id": "other"},
                         {"generation_constraint_receipt": None}, constraint_fields(GPQA)):
            with self.subTest(mutation=mutation):
                adapter.generate_text.return_value = {
                    "text": "no", "generation_constraint_path": path, **good, **mutation,
                }
                row, = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual(row["generation_status"], "failed")
                self.assertIn("grammar request receipt", row["generation_error"])

    def test_free_form_check_never_opts_into_raw_grammar(self):
        spec = CAPABILITY_BENCHMARKS["assistant_compositional_instruction_v2"]
        cases = _native_benchmark_cases(spec)[:1]
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary",
                             use_case="general_assistant", output_dir=self.tempdir, simulate=False)
        adapter = mock.Mock()
        adapter.generate_text.return_value = {"text": "{}"}
        _generate_predictions(adapter, request, spec, cases)
        adapter.native_raw_constraint_protocol.assert_not_called()
        self.assertNotIn("constraint_protocol", adapter.generate_text.call_args.kwargs)

    def test_resume_reuses_exact_completed_capability_cases(self):
        first_request = RunRequest(
            model="Qwen/Qwen3-8B",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )
        interrupted = _InterruptingCompositionalAdapter(interrupt_after=2)

        with self.assertRaises(KeyboardInterrupt):
            execute_capability_suite(interrupted, first_request)

        checkpoint_path = os.path.join(
            self.tempdir,
            "artifacts",
            "capability",
            "assistant_compositional_instruction_v2",
            "case-checkpoint.jsonl",
        )
        self.assertTrue(os.path.exists(checkpoint_path))
        with open(checkpoint_path, "r", encoding="utf-8") as handle:
            self.assertEqual(len(handle.readlines()), 3)
        with open(checkpoint_path, "a", encoding="utf-8") as handle:
            handle.write('{"record_type":"prediction"')

        resume_request = RunRequest(
            model="Qwen/Qwen3-8B",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
            resume=True,
        )
        resumed = _InterruptingCompositionalAdapter()
        events = []
        execution = execute_capability_suite(resumed, resume_request, progress_callback=events.append)

        self.assertEqual(resumed.calls, 2)
        self.assertEqual(execution.status, "completed")
        self.assertEqual(
            execution.benchmark_results["assistant_compositional_instruction_v2"]["primary_metric"]["value"],
            1.0,
        )
        self.assertEqual(len([item for item in events if item.get("checkpoint_reused")]), 2)
        self.assertTrue(os.path.exists(checkpoint_path))
        self.assertEqual(remove_capability_case_checkpoints(self.tempdir), 1)
        self.assertFalse(os.path.exists(checkpoint_path))

    def test_resume_keeps_scored_model_failures_but_retries_runtime_errors(self):
        for check, first, retry in (
            ("ifeval", {"text": ""}, False),
            ("evalplus_humaneval", {"text": "```python\ndef f(): pass"}, False),
            ("ifeval", RuntimeError("interrupted engine"), True),
            ("ifeval", {"status": "failed", "error": "not generated"}, True),
        ):
            with self.subTest(check=check, first=first), tempfile.TemporaryDirectory() as folder:
                request = RunRequest(
                    model="fixture", backend="llama.cpp", tier="canary", use_case="general_assistant",
                    benchmark_check_ids=[check], output_dir=folder, simulate=False,
                )
                spec = CAPABILITY_BENCHMARKS[check]
                cases = [
                    {"case_id": str(i), "task_id": str(i), "prompt": "def f():\n", "entry_point": "f"}
                    for i in range(2)
                ]
                adapter = mock.Mock(spec=["generate_text"])
                adapter.generate_text.side_effect = [first, KeyboardInterrupt()]
                with self.assertRaises(KeyboardInterrupt):
                    _generate_predictions(adapter, request, spec, cases)

                request.resume = True
                adapter.generate_text.reset_mock()
                adapter.generate_text.side_effect = [{"text": "```python\ndef f():\n    return 1\n```"}] * 2
                rows = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual(adapter.generate_text.call_count, 2 if retry else 1)
                self.assertEqual(rows[0]["generation_status"], "completed" if retry else "failed")
                if not retry:
                    self.assertEqual(rows[0]["generation_failure_kind"], "model_output")
                self.assertEqual(rows[1]["generation_status"], "completed")
                if not retry:
                    # An older Runner could have appended a replacement for the wrong answer.
                    replacement = dict(rows[1], case_id=rows[0]["case_id"])
                    _append_case_checkpoint(_case_checkpoint_path(request, check), replacement)
                self.assertEqual(_generate_predictions(adapter, request, spec, cases), rows)
                self.assertEqual(adapter.generate_text.call_count, 2 if retry else 1)

    def test_repeated_resume_keeps_checkpoint_records_separate_after_torn_append(self):
        check = "assistant_compositional_instruction_v2"
        for tail, completed in (("header", 0), ("prediction", 2), ("incomplete", 2), ("intact", 2)):
            with self.subTest(tail=tail):
                request = RunRequest(
                    model="Qwen/Qwen3-8B", backend="llama.cpp", tier="canary", use_case="general_assistant",
                    benchmark_check_ids=[check], output_dir=os.path.join(self.tempdir, tail), simulate=False,
                )
                with self.assertRaises(KeyboardInterrupt):
                    execute_capability_suite(_InterruptingCompositionalAdapter(interrupt_after=completed), request)
                path = os.path.join(request.output_dir, "artifacts", "capability", check, "case-checkpoint.jsonl")
                with open(path, "rb+") as handle:
                    original = handle.read()
                    if tail == "incomplete":
                        handle.write(b'{"record_type":"pred')
                    elif tail != "intact":
                        handle.truncate(len(original.rstrip(b"\r\n")))

                request.resume = True
                with self.assertRaises(KeyboardInterrupt):
                    execute_capability_suite(_InterruptingCompositionalAdapter(interrupt_after=1), request)
                with open(path, encoding="utf-8") as handle:
                    rows = [json.loads(line) for line in handle]
                self.assertEqual(rows[:-1], [json.loads(line) for line in original.splitlines()])
                self.assertEqual(rows[-1]["record_type"], "prediction")
                resumed = _InterruptingCompositionalAdapter()
                execution = execute_capability_suite(resumed, request)
                self.assertEqual(execution.status, "completed")
                self.assertEqual(resumed.calls, 4 - completed - 1)

    def test_failed_capability_checkpoint_is_retained_for_resume(self):
        benchmark_dir = os.path.join(
            self.tempdir,
            "artifacts",
            "capability",
            "ifeval",
        )
        os.makedirs(benchmark_dir)
        checkpoint_path = os.path.join(benchmark_dir, "case-checkpoint.jsonl")
        with open(checkpoint_path, "w", encoding="utf-8") as handle:
            handle.write('{"record_type":"header"}\n')
            handle.write('{"record_type":"prediction"}\n')
        with open(os.path.join(benchmark_dir, "summary.json"), "w", encoding="utf-8") as handle:
            json.dump({"benchmark_id": "ifeval", "status": "failed"}, handle)

        self.assertEqual(remove_capability_case_checkpoints(self.tempdir), 0)
        self.assertTrue(os.path.exists(checkpoint_path))

    def test_resume_rejects_mismatched_capability_checkpoint(self):
        request = RunRequest(
            model="Qwen/Qwen3-8B",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )
        with self.assertRaises(KeyboardInterrupt):
            execute_capability_suite(_InterruptingCompositionalAdapter(interrupt_after=1), request)

        checkpoint_path = os.path.join(
            self.tempdir,
            "artifacts",
            "capability",
            "assistant_compositional_instruction_v2",
            "case-checkpoint.jsonl",
        )
        with open(checkpoint_path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
        header = json.loads(lines[0])
        header["fingerprint_sha256"] = "0" * 64
        with open(checkpoint_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(header) + "\n")
            handle.writelines(lines[1:])

        request.resume = True
        adapter = _InterruptingCompositionalAdapter()
        with self.assertRaisesRegex(CapabilityCheckpointError, "refusing unsafe reuse.*different output directory"):
            execute_capability_suite(adapter, request)
        self.assertEqual(adapter.calls, 0)

    def test_resume_rejects_pre_direct_answer_protocol_checkpoint_version(self):
        request = RunRequest(
            model="Qwen/Qwen3-8B",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        with self.assertRaises(KeyboardInterrupt):
            execute_capability_suite(_InterruptingCompositionalAdapter(interrupt_after=1), request)

        checkpoint_path = os.path.join(
            self.tempdir,
            "artifacts",
            "capability",
            "reasoning_exact_answer_v1",
            "case-checkpoint.jsonl",
        )
        with open(checkpoint_path, "r", encoding="utf-8") as handle:
            lines = handle.readlines()
        header = json.loads(lines[0])
        header["checkpoint_version"] = "capability_case_checkpoint_v1"
        with open(checkpoint_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(header) + "\n")
            handle.writelines(lines[1:])

        request.resume = True
        adapter = _InterruptingCompositionalAdapter()
        with self.assertRaisesRegex(CapabilityCheckpointError, "refusing unsafe reuse.*different output directory"):
            execute_capability_suite(adapter, request)
        self.assertEqual(adapter.calls, 0)

    def test_resume_does_not_replace_inputs_on_template_or_scorer_drift(self):
        from pathlib import Path
        from infergrade.answer_constraints import RAW_CONSTRAINT_PROTOCOL
        from infergrade.capabilities import _prepare_benchmark_cases

        check = "reasoning_exact_answer_v1"
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary", use_case="reasoning",
                             benchmark_check_ids=[check], output_dir=self.tempdir, simulate=False)
        adapter = mock.Mock()
        adapter.native_raw_constraint_protocol.return_value = RAW_CONSTRAINT_PROTOCOL
        adapter.generate_text.side_effect = lambda **kwargs: {
            "text": "no", "generation_constraint_path": RAW_CONSTRAINT_PROTOCOL,
            **constraint_fields(kwargs["answer_constraint"]),
        }
        folder = Path(self.tempdir, "artifacts", "capability", check)
        self.assertEqual(execute_capability_suite(adapter, request).status, "completed")
        adapter.generate_text.reset_mock()
        request.resume = True
        (folder / "benchmark_metadata.json").write_text('{"revision":1}', encoding="utf-8")
        originals = {p: p.read_bytes() for p in folder.iterdir() if p.is_file()}
        for drift in ("template", "metadata", "preparation"):
            def prepare(spec, directory, tier):
                _prepare_benchmark_cases(spec, directory, tier)
                if drift == "template":
                    Path(directory, "cases.jsonl").write_text('{"prompt":"changed"}\n', encoding="utf-8")
                if drift == "metadata":
                    Path(directory, "benchmark_metadata.json").write_text('{"revision":2}', encoding="utf-8")
                if drift == "preparation":
                    raise RuntimeError("unavailable fixture")

            with self.subTest(drift=drift), mock.patch("infergrade.capabilities._prepare_benchmark_cases", prepare):
                with self.assertRaisesRegex(CapabilityCheckpointError, "Prepared inputs"):
                    execute_capability_suite(adapter, request)
                self.assertEqual({p: p.read_bytes() for p in originals}, originals)
                self.assertFalse(list(folder.parent.glob(".prepare-*")))
        self.assertEqual(execute_capability_suite(adapter, request).status, "completed")
        adapter.generate_text.assert_not_called()

    def test_resume_preserves_damaged_complete_checkpoint_rows(self):
        check = "reasoning_exact_answer_v1"
        request = RunRequest(
            model="local/test", backend="llama.cpp", tier="canary", use_case="reasoning",
            benchmark_check_ids=[check], output_dir=self.tempdir, simulate=False,
        )
        with self.assertRaises(KeyboardInterrupt):
            execute_capability_suite(_InterruptingCompositionalAdapter(interrupt_after=1), request)
        path = os.path.join(self.tempdir, "artifacts", "capability", check, "case-checkpoint.jsonl")
        with open(path, "rb") as handle:
            header, saved = handle.readlines()
        request.resume = True
        adapter = _InterruptingCompositionalAdapter()
        for damaged in (b"[]\n" + saved, header + b"[]\n" + saved, header + b"broken\n" + saved):
            with open(path, "wb") as handle:
                handle.write(damaged)
            with self.assertRaisesRegex(CapabilityCheckpointError, "different output directory"):
                execute_capability_suite(adapter, request)
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), damaged)
        self.assertEqual(adapter.calls, 0)

    def test_compositional_standard_fixture_retains_twenty_four_pinned_cases(self):
        cases = _native_benchmark_cases(CAPABILITY_BENCHMARKS["assistant_compositional_instruction_v2"])

        self.assertEqual(len(cases), 24)
        self.assertEqual(len({item["case_id"] for item in cases}), 24)
        self.assertEqual(cases[-1]["case_id"], "assistant-compose-reconcile-sources")
        self.assertEqual(cases[-1]["expected_json"]["checksum"], 13)

    def test_context_retrieval_standard_covers_three_buckets_without_headline_suite_membership(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["context_retrieval_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = execute_capability_suite(_ContextRetrievalPassingAdapter(), request)
        result = execution.benchmark_results["context_retrieval_reference_v1"]

        self.assertEqual(result["primary_metric"]["value"], 1.0)
        self.assertEqual(result["metrics"]["format_violation_count"], 3)
        self.assertEqual(set(result["metrics"]["context_bucket_metrics"]), {"4096", "8192", "16384"})
        for bucket in result["metrics"]["context_bucket_metrics"].values():
            self.assertEqual(bucket["accuracy"], 1.0)
            self.assertTrue(bucket["observed_input_tokens"])
        artifact_path = execution.artifacts["context_retrieval_reference_v1"]["capability_run_path"]
        with open(artifact_path, encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["surface"], "local_context_capability")
        self.assertIn("context_bucket_metrics", artifact["summary"])

    def test_compositional_extra_prose_is_scored_incorrect_not_accepted(self):
        class _ProseAdapter(_CompositionalPassingAdapter):
            def generate_text(self, request, prompt, max_tokens):
                result = super().generate_text(request, prompt, max_tokens)
                result["text"] = "Answer: " + result["text"]
                return result

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_ProseAdapter(), request)

        result = execution.benchmark_results["assistant_compositional_instruction_v2"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["primary_metric"]["value"], 0.0)
        self.assertEqual(result["metrics"]["malformed_output_count"], 4)

    def test_compositional_ignores_llama_cpp_terminal_marker_only(self):
        class _TerminalMarkerAdapter(_CompositionalPassingAdapter):
            def generate_text(self, request, prompt, max_tokens):
                result = super().generate_text(request, prompt, max_tokens)
                result["text"] += " [end of text]"
                return result

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_TerminalMarkerAdapter(), request)

        result = execution.benchmark_results["assistant_compositional_instruction_v2"]
        self.assertEqual(result["primary_metric"]["value"], 1.0)
        self.assertEqual(result["metrics"]["malformed_output_count"], 0)

    def test_compositional_reports_semantic_json_separately_from_format_compliance(self):
        class _FencedAdapter(_CompositionalPassingAdapter):
            def generate_text(self, request, prompt, max_tokens):
                result = super().generate_text(request, prompt, max_tokens)
                result["text"] = "```json\n%s\n```" % result["text"]
                return result

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["assistant_compositional_instruction_v2"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_FencedAdapter(), request)

        result = execution.benchmark_results["assistant_compositional_instruction_v2"]
        self.assertEqual(result["primary_metric"]["value"], 0.0)
        self.assertEqual(result["metrics"]["semantic_task_accuracy"], 1.0)
        self.assertEqual(result["metrics"]["format_violation_count"], 4)
        self.assertEqual(result["metrics"]["malformed_output_count"], 0)
        self.assertTrue(all(item["error_class"] == "format_violation" for item in result["case_results"]))

    def test_evalplus_prompts_request_dataset_specific_completion_shapes(self):
        humaneval = _generation_prompt_for_case(
            CAPABILITY_BENCHMARKS["evalplus_humaneval"],
            {"prompt": "def add(a, b):\n"},
        )
        mbpp = _generation_prompt_for_case(
            CAPABILITY_BENCHMARKS["evalplus_mbpp"],
            {"prompt": '"""Write add."""'},
        )

        self.assertIn("only the indented function body", humaneval)
        self.assertIn("def add(a, b):", humaneval)
        self.assertIn("only executable Python code", mbpp)
        self.assertIn('"""Write add."""', mbpp)

    def test_humaneval_normalization_extracts_fenced_full_function_body(self):
        raw = (
            "Here is the solution:\n\n```python\n"
            "from typing import List\n\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    for index, left in enumerate(numbers):\n"
            "        for right in numbers[index + 1:]:\n"
            "            if abs(left - right) < threshold:\n"
            "                return True\n"
            "    return False\n"
            "```\nThat checks every pair. [end of text]"
        )

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {
                "entry_point": "has_close_elements",
                "prompt": "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n",
            },
            raw,
        )

        self.assertTrue(completion.startswith("    for index"))
        self.assertTrue(completion.endswith("    return False"))
        self.assertNotIn("def has_close_elements", completion)
        self.assertEqual(metadata["method"], "python_fence_to_function_body")
        self.assertTrue(metadata["changed"])
        self.assertIsNone(metadata["error"])

    def test_humaneval_normalization_nests_required_helper_and_ignores_test_calls(self):
        raw = (
            "```python\n"
            "def helper(value):\n"
            "    return value + 1\n\n"
            "def solve(value):\n"
            "    return helper(value)\n\n"
            "print(solve(2))\n"
            "```"
        )

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": "def solve(value):\n"},
            raw,
        )

        self.assertIn("    def helper(value):", completion)
        self.assertIn("        return value + 1", completion)
        self.assertTrue(completion.endswith("    return helper(value)"))
        self.assertNotIn("print(solve(2))", completion)
        self.assertEqual(metadata["method"], "python_fence_to_function_body")
        self.assertIsNone(metadata["error"])

    def test_humaneval_normalization_fails_closed_on_decorated_helper(self):
        raw = (
            "```python\n"
            "@cache\n"
            "def helper(value):\n"
            "    return value + 1\n\n"
            "def solve(value):\n"
            "    return helper(value)\n"
            "```"
        )

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": "def solve(value):\n"},
            raw,
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_function_body_extraction")

    def test_humaneval_normalization_fails_closed_on_module_state_dependency(self):
        raw = (
            "```python\n"
            "cache = {}\n\n"
            "def solve(value):\n"
            "    cache[value] = value\n"
            "    return cache[value]\n"
            "```"
        )

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": "def solve(value):\n"},
            raw,
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_function_body_extraction")

    def test_humaneval_normalization_fails_closed_on_decorated_entry_point(self):
        raw = "```python\n@cache\ndef solve(value):\n    return value\n```"

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": "def solve(value):\n"},
            raw,
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_function_body_extraction")

    def test_humaneval_normalization_preserves_raw_body_completion(self):
        raw = "    return a + b\n[end of text]"

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "add", "prompt": "def add(a, b):\n"},
            raw,
        )

        self.assertEqual(completion, "    return a + b")
        self.assertEqual(metadata["method"], "raw_completion")
        self.assertIsNone(metadata["error"])

    def test_mbpp_normalization_keeps_fenced_full_function(self):
        raw = "Explanation.\n```python\ndef add(a, b):\n    return a + b\n```\nMore explanation."

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_mbpp",
            {"entry_point": "add"},
            raw,
        )

        self.assertEqual(completion, "def add(a, b):\n    return a + b")
        self.assertEqual(metadata["method"], "python_fence")
        self.assertIsNone(metadata["error"])

    def test_evalplus_normalization_fails_closed_on_unclosed_fence(self):
        completion, metadata = _normalize_evalplus_completion(
            "evalplus_mbpp",
            {"entry_point": "add"},
            "```python\ndef add(a, b):\n    return a + b",
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_unclosed_code_fence")
        self.assertIn("unclosed Markdown code fence", metadata["error"])

    def test_evalplus_normalization_fails_closed_on_multiple_fences(self):
        completion, metadata = _normalize_evalplus_completion(
            "evalplus_mbpp",
            {"entry_point": "add", "prompt": '"""Write add."""\n'},
            "```python\ndef helper():\n    return 1\n```\n```python\ndef add(a, b):\n    return a + b\n```",
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_ambiguous_code_fences")
        self.assertIn("multiple Markdown code fences", metadata["error"])

    def test_evalplus_normalization_fails_closed_on_closed_then_unclosed_fence(self):
        completion, metadata = _normalize_evalplus_completion(
            "evalplus_mbpp",
            {"entry_point": "add", "prompt": '"""Write add."""\n'},
            "```python\ndef add(a, b):\n    return a + b\n```\n```python\ndef trailing():\n    pass",
        )

        self.assertEqual(completion, "")
        self.assertEqual(metadata["method"], "failed_ambiguous_code_fences")
        self.assertIn("unmatched or additional", metadata["error"])

    def test_humaneval_raw_multiline_string_may_contain_fence_and_entry_point_text(self):
        raw = '    return """\n```\ndef solve(value):\n    pass\n```\n"""'

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": "def solve(value):\n"},
            raw,
        )

        self.assertEqual(completion, raw)
        self.assertEqual(metadata["method"], "raw_completion")
        self.assertIsNone(metadata["error"])

    def test_humaneval_unfenced_full_function_is_converted_despite_complete_prompt(self):
        prompt = 'def solve(value):\n    """Return the input value."""\n'
        raw = "def solve(value):\n    return value"

        completion, metadata = _normalize_evalplus_completion(
            "evalplus_humaneval",
            {"entry_point": "solve", "prompt": prompt},
            raw,
        )

        self.assertEqual(completion, "    return value")
        self.assertEqual(metadata["method"], "raw_completion_to_function_body")
        self.assertIsNone(metadata["error"])

    def test_resolve_capability_suite_expands_standard_coding_lane(self):
        suite = resolve_capability_suite("agentic_coding", "standard")
        self.assertEqual(suite["suite_id"], "coding_standard_v3")
        self.assertEqual(suite["benchmark_ids"], ["evalplus_humaneval", "evalplus_mbpp"])

    def test_capability_images_follow_selected_suite(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="gold",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        images = capability_images_for_request(request)
        self.assertEqual([item["benchmark_id"] for item in images], ["evalplus_humaneval", "evalplus_mbpp"])

    def test_capability_images_skip_native_multiturn_benchmark(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        self.assertEqual(capability_images_for_request(request), [])

    def test_capability_images_skip_native_coding_static_benchmark(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        self.assertEqual(capability_images_for_request(request), [])

    def test_capability_images_skip_native_reasoning_benchmark(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        self.assertEqual(capability_images_for_request(request), [])

    def test_capability_images_include_mmlu_pro_reference_when_selected(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="gold",
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        images = capability_images_for_request(request)
        self.assertEqual([item["benchmark_id"] for item in images], ["mmlu_pro_reference_v1"])
        self.assertEqual(images[0]["image"], "ghcr.io/bfogels/infergrade-mmlu-pro:%s" % __version__)

    def test_capability_images_include_gpqa_reference_when_selected(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            benchmark_check_ids=["gpqa_diamond_reference_v1"],
        )
        images = capability_images_for_request(request)

        self.assertEqual([item["benchmark_id"] for item in images], ["gpqa_diamond_reference_v1"])
        self.assertEqual(images[0]["image"], "ghcr.io/bfogels/infergrade-gpqa:%s" % __version__)

    def test_capability_images_include_longbench_v2_reference_when_selected(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["longbench_v2_local_reference_v1"],
        )
        images = capability_images_for_request(request)

        self.assertEqual([item["benchmark_id"] for item in images], ["longbench_v2_local_reference_v1"])
        self.assertEqual(images[0]["image"], "ghcr.io/bfogels/infergrade-longbench-v2:%s" % __version__)
        self.assertEqual(
            CAPABILITY_BENCHMARKS["longbench_v2_local_reference_v1"].case_limits,
            {"canary": 6, "standard": 12, "gold": 23},
        )

    def test_longbench_v2_malformed_output_gate_and_claim_boundary_are_narrow(self):
        spec = CAPABILITY_BENCHMARKS["longbench_v2_local_reference_v1"]
        gate = _multiple_choice_output_shape_gate(
            spec,
            [{"generation_status": "completed"} for _ in range(12)],
            {
                "metrics": {"total_count": 12, "malformed_output_count": 7},
                "case_results": [
                    {"predicted": None if index < 7 else "A"}
                    for index in range(12)
                ],
            },
        )
        boundary = _multiple_choice_artifact_claim_boundary(
            "longbench_v2_local_reference_v1", "scored"
        )

        self.assertEqual(gate["status"], "blocked")
        self.assertIn("dominant_malformed_output", gate["reason_codes"])
        unsupported = " ".join(boundary["unsupported_claims"])
        self.assertIn("not an official LongBench v2 score", unsupported)
        self.assertIn("medium or long strata", unsupported)

    def test_capability_images_include_bfcl_reference_when_selected(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["bfcl_local_reference_v1"],
        )
        images = capability_images_for_request(request)

        self.assertEqual([item["benchmark_id"] for item in images], ["bfcl_local_reference_v1"])
        self.assertEqual(images[0]["image"], "ghcr.io/bfogels/infergrade-bfcl:%s" % __version__)

    def test_bfcl_dominant_malformed_output_is_quarantined(self):
        spec = CAPABILITY_BENCHMARKS["bfcl_local_reference_v1"]
        gate = _structured_tool_use_output_shape_gate(
            spec,
            [{"generation_status": "completed"} for _ in range(5)],
            {
                "primary_metric": {"name": "accuracy", "value": 0.2},
                "metrics": {"total_count": 5, "malformed_output_count": 3},
            },
        )

        self.assertEqual(gate["status"], "blocked")
        self.assertEqual(gate["malformed_output_rate"], 0.6)
        self.assertEqual(gate["reason_codes"], ["dominant_malformed_structured_tool_output"])

    def test_bfcl_capability_artifact_preserves_local_claim_and_privacy_boundaries(self):
        spec = CAPABILITY_BENCHMARKS["bfcl_local_reference_v1"]
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["bfcl_local_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        cases = [
            {
                "case_id": "bfcl_v4/simple_1",
                "task_id": "bfcl_v4/simple_1",
                "category": "simple_python",
                "ground_truth": [{"private.tool": {"secret_argument": ["fixture-secret"]}}],
            }
        ]
        predictions = [
            {
                "task_id": "bfcl_v4/simple_1",
                "generation_status": "completed",
                "completion": '[{"name":"private.tool","arguments":{"secret_argument":"fixture-secret"}}]',
            }
        ]
        summary = {
            "status": "completed",
            "primary_metric": {"name": "accuracy", "value": 1.0},
            "metrics": {
                "accuracy": 1.0,
                "correct_count": 1,
                "total_count": 1,
                "malformed_output_count": 0,
            },
            "case_results": [
                {
                    "case_id": "bfcl_v4/simple_1",
                    "task_id": "bfcl_v4/simple_1",
                    "category": "simple_python",
                    "correct": True,
                    "function_selection_correct": True,
                    "malformed": False,
                    "error_type": None,
                }
            ],
            "category_metrics": {"simple_python": {"accuracy": 1.0, "correct_count": 1, "total_count": 1}},
            "scoring_policy": "infergrade_bfcl_structured_call_accuracy_v1",
            "container_runtime": {
                "container_image": "infergrade-bfcl:local",
                "container_image_id": "sha256:bfcl",
                "container_repo_digests": [],
            },
        }
        with open(os.path.join(self.tempdir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "dataset_revision": "fixture-revision",
                    "snapshot_sha256": "fixture-snapshot-sha",
                    "sample_policy": "category_round_robin_1_v2",
                    "selection_digest_algorithm": "sorted_utf8_newline_sha256_v1",
                    "selection_sha256": "a" * 64,
                    "case_count": 1,
                    "category_count": 1,
                },
                handle,
            )

        path = _write_multiple_choice_capability_run_artifact(
            request,
            spec,
            self.tempdir,
            cases,
            predictions,
            summary,
        )
        with open(path, encoding="utf-8") as handle:
            artifact = json.load(handle)

        self.assertEqual(artifact["protocol"]["scorer_type"], "json_schema")
        self.assertTrue(
            artifact["protocol"]["fixture_revision"].startswith(
                "bfcl_local_reference_v1_selection_"
            )
        )
        self.assertEqual(
            artifact["protocol"]["source_snapshot_sha256"],
            "fixture-snapshot-sha",
        )
        self.assertEqual(
            artifact["protocol"]["selection_sha256"],
            selection_digest(["bfcl_v4/simple_1"], SORTED_UTF8_NEWLINE_SHA256_V1),
        )
        self.assertEqual(
            artifact["protocol"]["selection_digest_algorithm"],
            "sorted_utf8_newline_sha256_v1",
        )
        self.assertEqual(artifact["evidence"]["surface"], "local_assistant_capability")
        self.assertEqual(artifact["tasks"][0]["score"], 1.0)
        self.assertNotIn("expected", artifact["tasks"][0])
        self.assertNotIn("predicted", artifact["tasks"][0])
        self.assertNotIn("fixture-secret", json.dumps(artifact))
        self.assertIn(
            "This is not an official BFCL V4 leaderboard score.",
            artifact["claim_boundary"]["unsupported_claims"],
        )

    def test_container_fixture_identity_separates_exact_subsets(self):
        spec = CAPABILITY_BENCHMARKS["bfcl_local_reference_v1"]
        common = {
            "dataset_revision": "fixture-revision",
            "snapshot_sha256": "fixture-snapshot-sha",
            "sample_policy": "category_round_robin_11_v2",
            "case_count": 11,
            "selection_digest_algorithm": "sorted_utf8_newline_sha256_v1",
        }

        first = _container_fixture_revision(
            spec,
            {**common, "selection_sha256": "selection-a"},
            {},
        )
        second = _container_fixture_revision(
            spec,
            {**common, "selection_sha256": "selection-b"},
            {},
        )
        larger = _container_fixture_revision(
            spec,
            {
                **common,
                "sample_policy": "category_round_robin_55_v2",
                "case_count": 55,
                "selection_sha256": "selection-c",
            },
            {},
        )

        self.assertNotEqual(first, second)
        self.assertNotEqual(first, larger)
        alternate_serialization = _container_fixture_revision(
            spec,
            {
                **common,
                "selection_digest_algorithm": "sorted_json_string_array_sha256_v1",
                "selection_sha256": "selection-a",
            },
            {},
        )
        self.assertNotEqual(first, alternate_serialization)

    def test_native_fixture_identity_separates_exact_tier_subsets(self):
        cases = [
            {"task_id": "stateful_tool_loop_diagnostic_v1/case-%d" % index}
            for index in range(24)
        ]

        canary = _selected_fixture_revision(
            "stateful_tool_loop_diagnostic_v1",
            "2026-08-stateful-tool-loop-v1",
            cases[:8],
        )
        standard = _selected_fixture_revision(
            "stateful_tool_loop_diagnostic_v1",
            "2026-08-stateful-tool-loop-v1",
            cases[:16],
        )
        alternate = _selected_fixture_revision(
            "stateful_tool_loop_diagnostic_v1",
            "2026-08-stateful-tool-loop-v1",
            cases[8:16],
        )

        self.assertNotEqual(canary, standard)
        self.assertNotEqual(canary, alternate)

    def test_capability_images_include_repository_edit_diagnostic_when_selected(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            benchmark_check_ids=["repository_edit_smoke_v1"],
        )
        images = capability_images_for_request(request)

        self.assertEqual([item["benchmark_id"] for item in images], ["repository_edit_smoke_v1"])
        self.assertEqual(
            images[0]["image"],
            "ghcr.io/bfogels/infergrade-repository-edit:%s" % __version__,
        )

    def test_repository_edit_dominant_malformed_patches_are_quarantined(self):
        spec = CAPABILITY_BENCHMARKS["repository_edit_smoke_v1"]
        gate = _repository_edit_output_shape_gate(
            spec,
            [{"generation_status": "completed"} for _ in range(3)],
            {
                "primary_metric": {"name": "task_success_rate", "value": 0.0},
                "metrics": {"total_count": 3, "malformed_patch_count": 2},
            },
        )

        self.assertEqual(gate["status"], "blocked")
        self.assertEqual(gate["reason_codes"], ["dominant_malformed_patch_output"])
        self.assertEqual(gate["strict_primary_metric"]["value"], 0.0)

    def test_repository_edit_artifact_is_diagnostic_and_records_container_sandbox(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["repository_edit_smoke_v1"],
        )
        benchmark_dir = os.path.join(self.tempdir, "repo-edit")
        os.makedirs(benchmark_dir)
        with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "fixture_revision": "2026-08-repository-edit-v1",
                    "sample_policy": "pinned_fixture_order_v1",
                    "case_count": 1,
                },
                handle,
            )
        cases = [
            {
                "case_id": "repository_edit/simple",
                "task_id": "repository_edit/simple",
                "category": "repair",
            }
        ]
        predictions = [
            {
                "case_id": "repository_edit/simple",
                "task_id": "repository_edit/simple",
                "generation_status": "completed",
                "completion": "--- a/a.py\n+++ b/a.py\n",
            }
        ]
        summary = {
            "status": "completed",
            "primary_metric": {"name": "task_success_rate", "value": 1.0},
            "metrics": {
                "total_count": 1,
                "passed_count": 1,
                "malformed_patch_count": 0,
                "patch_apply_failure_count": 0,
                "test_failure_count": 0,
                "timeout_count": 0,
            },
            "case_results": [
                {
                    "task_id": "repository_edit/simple",
                    "category": "repair",
                    "score": 1.0,
                    "passed": True,
                    "error_class": None,
                }
            ],
            "scoring_policy": "repo_edit_task_success_v1",
            "fixture_revision": "2026-08-repository-edit-v1",
            "generation_failure_severity": "none",
            "container_runtime": {
                "container_image": "ghcr.io/bfogels/infergrade-repository-edit:%s" % __version__,
                "container_image_id": "sha256:repo-edit",
                "sandbox_policy": {"policy_version": "capability_container_isolation_v1"},
            },
        }

        path = _write_repository_edit_capability_run_artifact(
            request,
            CAPABILITY_BENCHMARKS["repository_edit_smoke_v1"],
            benchmark_dir,
            cases,
            predictions,
            summary,
        )
        with open(path, encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["surface"], "local_coding_capability")
        self.assertEqual(artifact["protocol"]["scorer_type"], "unit_test")
        self.assertTrue(
            artifact["protocol"]["fixture_revision"].startswith(
                "repository_edit_smoke_v1_selection_"
            )
        )
        self.assertEqual(
            artifact["protocol"]["source_fixture_revision"],
            "2026-08-repository-edit-v1",
        )
        self.assertEqual(
            artifact["protocol"]["selection_digest_algorithm"],
            "sorted_utf8_newline_sha256_v1",
        )
        self.assertEqual(len(artifact["protocol"]["selection_sha256"]), 64)
        self.assertEqual(artifact["summary"]["score"], 1.0)
        self.assertEqual(
            artifact["subject"]["runtime"]["sandbox_policy"]["policy_version"],
            "capability_container_isolation_v1",
        )
        unsupported = " ".join(artifact["claim_boundary"]["unsupported_claims"])
        self.assertIn("zero headline-score weight", unsupported)

        model_output_summary = {
            **summary,
            "primary_metric": {"name": "task_success_rate", "value": 0.0},
            "metrics": {
                **summary["metrics"],
                "passed_count": 0,
                "malformed_patch_count": 1,
            },
            "case_results": [
                {
                    "task_id": "repository_edit/simple",
                    "category": "repair",
                    "score": 0.0,
                    "passed": False,
                    "error_class": "malformed_patch",
                }
            ],
            "generation_failure_severity": "all_failed",
            "unscored_generation_failure_severity": "none",
            "unscored_generation_failure_count": 0,
        }
        model_output_path = _write_repository_edit_capability_run_artifact(
            request,
            CAPABILITY_BENCHMARKS["repository_edit_smoke_v1"],
            benchmark_dir,
            cases,
            [
                {
                    "task_id": "repository_edit/simple",
                    "generation_status": "failed",
                    "generation_failure_kind": "model_output",
                    "completion": "",
                }
            ],
            model_output_summary,
        )
        with open(model_output_path, encoding="utf-8") as handle:
            model_output_artifact = json.load(handle)
        self.assertEqual(model_output_artifact["summary"]["state"], "scored")
        self.assertEqual(model_output_artifact["summary"]["score"], 0.0)
        self.assertEqual(model_output_artifact["tasks"][0]["state"], "scored")
        self.assertEqual(model_output_artifact["tasks"][0]["score"], 0.0)

    def test_gpqa_claim_boundary_names_gpqa_instead_of_mmlu_pro(self):
        boundary = _multiple_choice_artifact_claim_boundary(
            "gpqa_diamond_reference_v1",
            "scored",
        )

        unsupported = " ".join(boundary["unsupported_claims"])
        self.assertIn("Sampled GPQA Diamond reference evidence", unsupported)
        self.assertNotIn("Sampled MMLU-Pro reference evidence", unsupported)

    def test_execute_native_multiturn_benchmark_scores_constraints_without_docker(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_MemoryPassingAdapter(), request)
        container_mock.assert_not_called()
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.score_details["observed_weighted_score"], None)
        self.assertEqual(execution.score_details["coverage"]["coverage_fraction"], 0.0)
        self.assertEqual(execution.score_details["diagnostic_components"][0]["score"], 1.0)
        self.assertEqual(execution.confidence, None)
        self.assertEqual(execution.component_scores["multiturn_chat_memory_v1"], 1.0)
        result = execution.benchmark_results["multiturn_chat_memory_v1"]
        self.assertEqual(result["primary_metric"]["name"], "constraint_retention_accuracy")
        self.assertEqual(result["metrics"]["passed_constraints"], result["metrics"]["total_constraints"])
        benchmark_dir = os.path.join(self.tempdir, "artifacts", "capability", "multiturn_chat_memory_v1")
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "cases.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "predictions.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "summary.json")))
        capability_run_path = execution.artifacts["multiturn_chat_memory_v1"]["capability_run_path"]
        self.assertTrue(os.path.exists(capability_run_path))
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["artifact_kind"], "capability_run")
        self.assertEqual(artifact["evidence"]["lane"], "decision")
        self.assertEqual(artifact["evidence"]["surface"], "local_assistant_capability")
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 1.0)
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored"})
        self.assertEqual(artifact["protocol"]["scorer_type"], "exact_match")
        self.assertIn("This is not a global assistant capability score.", artifact["claim_boundary"]["unsupported_claims"])
        capability_summary_path = execution.artifacts["_summary"]["capability_summary_path"]
        self.assertTrue(os.path.exists(capability_summary_path))
        with open(capability_summary_path, "r", encoding="utf-8") as handle:
            capability_summary = json.load(handle)
        self.assertEqual(capability_summary["artifact_kind"], "capability_summary")
        self.assertEqual(
            capability_summary["next_recommended_benchmark_action"]["action"],
            "run_coding_decision_lane",
        )

    def test_native_capability_records_backend_reported_time_and_output_tokens_per_task(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_MeasuredMemoryAdapter(), request)

        performance = execution.task_performance
        self.assertEqual(performance["attempted_task_count"], 5)
        self.assertEqual(performance["timed_task_count"], 5)
        self.assertEqual(performance["output_token_task_count"], 5)
        self.assertEqual(performance["time_per_task_seconds_median"], 2.0)
        self.assertEqual(performance["output_tokens_per_task_median"], 12.0)
        self.assertEqual(performance["decode_tokens_per_second_median"], 40.0)
        self.assertEqual(performance["total_output_tokens"], 60)
        self.assertEqual(performance["measurement_sources"], ["fixture_backend_timings"])

        capability_run_path = execution.artifacts["multiturn_chat_memory_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["tasks"][0]["latency_ms"], 2000.0)
        self.assertEqual(artifact["tasks"][0]["output_tokens"], 12)
        self.assertEqual(artifact["summary"]["duration_seconds"], 10.0)
        self.assertEqual(artifact["summary"]["output_tokens"], 60)
        self.assertEqual(artifact["summary"]["task_performance"]["time_per_task_seconds_median"], 2.0)

    def test_native_multiturn_preserves_generation_failures_without_docker(self):
        class _FailingMemoryAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                raise RuntimeError("native adapter unavailable")

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            output_dir=self.tempdir,
            simulate=False,
            generation_preset="deterministic_direct_answer_v1",
        )
        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_FailingMemoryAdapter(), request)
        container_mock.assert_not_called()
        self.assertEqual(execution.status, "failed")
        result = execution.benchmark_results["multiturn_chat_memory_v1"]
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["primary_metric"]["value"], None)
        self.assertEqual(result["generation_failure_severity"], "all_failed")
        benchmark_dir = os.path.join(self.tempdir, "artifacts", "capability", "multiturn_chat_memory_v1")
        predictions = []
        with open(os.path.join(benchmark_dir, "predictions.jsonl"), "r", encoding="utf-8") as handle:
            for line in handle:
                predictions.append(json.loads(line))
        self.assertTrue(predictions)
        self.assertEqual({item["generation_status"] for item in predictions}, {"failed"})
        self.assertEqual({item["generation_error"] for item in predictions}, {"native adapter unavailable"})
        self.assertEqual(
            {item["generation_preset_id"] for item in predictions},
            {"deterministic_direct_answer_v1"},
        )
        capability_run_path = execution.artifacts["multiturn_chat_memory_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["state"], "failed")
        self.assertEqual(artifact["summary"]["score"], None)
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"failed"})
        self.assertEqual({task["error_class"] for task in artifact["tasks"]}, {"generation_failed"})
        self.assertIn("attempted the pinned multi-turn assistant", artifact["claim_boundary"]["supported_claims"][0])
        self.assertNotIn("completed the pinned multi-turn assistant", " ".join(artifact["claim_boundary"]["supported_claims"]))
        summary = summarize_capability_execution(request, execution, completed_at="2026-04-29T12:00:00Z")
        self.assertEqual(summary["capability_state"], "failed")
        self.assertIn("generation_failures_exhausted", summary["capability_reason_codes"])

    def test_native_multiturn_partial_generation_failures_emit_partial_artifact(self):
        class _PartiallyFailingMemoryAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "HARBOR-17" in prompt:
                    raise RuntimeError("one native generation failed")
                return _MemoryPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            benchmark_check_ids=["multiturn_chat_memory_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_PartiallyFailingMemoryAdapter(), request)

        self.assertEqual(execution.status, "partial")
        result = execution.benchmark_results["multiturn_chat_memory_v1"]
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["generation_failure_severity"], "partial")
        capability_run_path = execution.artifacts["multiturn_chat_memory_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["state"], "partial")
        self.assertIsNotNone(artifact["summary"]["score"])
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored", "failed"})
        self.assertIn("partial generation failures", artifact["claim_boundary"]["supported_claims"][0])
        self.assertNotIn("completed the pinned multi-turn assistant", " ".join(artifact["claim_boundary"]["supported_claims"]))

    def test_execute_native_coding_static_benchmark_scores_constraints_without_docker(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_CodingStaticPassingAdapter(), request)

        container_mock.assert_not_called()
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.score_details["observed_weighted_score"], 1.0)
        self.assertEqual(execution.score_details["coverage"]["coverage_fraction"], 0.15)
        self.assertEqual(execution.component_scores["coding_static_repair_v1"], 1.0)
        result = execution.benchmark_results["coding_static_repair_v1"]
        self.assertEqual(result["primary_metric"]["name"], "static_constraint_accuracy")
        self.assertEqual(result["metrics"]["passed_constraints"], result["metrics"]["total_constraints"])
        benchmark_dir = os.path.join(self.tempdir, "artifacts", "capability", "coding_static_repair_v1")
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "cases.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "predictions.jsonl")))
        self.assertTrue(os.path.exists(os.path.join(benchmark_dir, "summary.json")))
        capability_run_path = execution.artifacts["coding_static_repair_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["artifact_kind"], "capability_run")
        self.assertEqual(artifact["evidence"]["lane"], "decision")
        self.assertEqual(artifact["evidence"]["surface"], "local_coding_capability")
        self.assertEqual(artifact["evidence"]["grade"], "thin_local_sample")
        self.assertEqual(artifact["evidence"]["confidence_label"], "thin_local_sample")
        self.assertTrue(artifact["evidence"]["experimental"])
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 1.0)
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored"})
        self.assertEqual(artifact["protocol"]["scorer_type"], "static_check")
        self.assertEqual(artifact["protocol"]["scoring_policy"], "deterministic_static_code_constraints_v1")
        self.assertIn("This is not a SWE-bench or LiveCodeBench result.", artifact["claim_boundary"]["unsupported_claims"])

    def test_native_coding_static_benchmark_preserves_malformed_and_generation_failures(self):
        class _MixedFailureCodingAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "clamp_score" in prompt:
                    return {"text": "I would clamp it with a conditional.", "status": "completed", "error": None}
                if "parse_model_pair" in prompt:
                    raise RuntimeError("native coding generation failed")
                return _CodingStaticPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_MixedFailureCodingAdapter(), request)

        container_mock.assert_not_called()
        self.assertEqual(execution.status, "partial")
        result = execution.benchmark_results["coding_static_repair_v1"]
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["generation_failure_severity"], "partial")
        self.assertEqual(result["metrics"]["malformed_output_count"], 1)
        self.assertEqual(result["primary_metric"]["value"], 0.5)
        self.assertEqual(result["metrics"]["total_count"], 2)
        self.assertEqual(result["unscored_generation_failure_count"], 1)
        capability_run_path = execution.artifacts["coding_static_repair_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["state"], "partial")
        self.assertEqual(
            {task["error_class"] for task in artifact["tasks"] if task["state"] == "failed"},
            {"generation_failed"},
        )
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored", "failed"})
        malformed_task = next(
            task for task in artifact["tasks"] if task.get("error_class") == "malformed_output"
        )
        self.assertEqual(malformed_task["state"], "scored")
        self.assertEqual(malformed_task["score"], 0.0)
        self.assertIn("partial generation or malformed-output failures", artifact["claim_boundary"]["supported_claims"][0])
        self.assertNotIn("completed the pinned coding", " ".join(artifact["claim_boundary"]["supported_claims"]))

    def test_native_coding_static_scores_only_closed_python_fence(self):
        class _ProseOnlyCodingAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "clamp_score" in prompt:
                    return {
                        "text": (
                            "Use def clamp_score(value): if value < 0 return 0 if value > 1 return 1 return value.\n"
                            "```python\n"
                            "pass\n"
                            "```"
                        ),
                        "status": "completed",
                        "error": None,
                    }
                return _CodingStaticPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_ProseOnlyCodingAdapter(), request)

        self.assertEqual(execution.status, "completed")
        result = execution.benchmark_results["coding_static_repair_v1"]
        self.assertEqual(result["status"], "completed")
        self.assertEqual(execution.component_scores["coding_static_repair_v1"], 0.666667)
        self.assertEqual(result["metrics"]["malformed_output_count"], 1)
        case_results = result["case_results"]
        clamp_result = next(item for item in case_results if item["case_id"] == "coding-static-clamp-score")
        self.assertEqual(clamp_result["state"], "scored")
        self.assertEqual(clamp_result["error_class"], "malformed_output")
        self.assertEqual(clamp_result["score"], 0.0)
        capability_run_path = execution.artifacts["coding_static_repair_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        malformed_task = next(
            task for task in artifact["tasks"] if task.get("error_class") == "malformed_output"
        )
        self.assertEqual(malformed_task["state"], "scored")
        self.assertEqual(malformed_task["score"], 0.0)

    def test_native_coding_static_rejects_unclosed_python_fence(self):
        class _UnclosedFenceCodingAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "clamp_score" in prompt:
                    return {
                        "text": (
                            "```python\n"
                            "def clamp_score(value):\n"
                            "    if value < 0:\n"
                            "        return 0\n"
                            "    if value > 1:\n"
                            "        return 1\n"
                            "    return value\n"
                        ),
                        "status": "completed",
                        "error": None,
                    }
                return _CodingStaticPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_UnclosedFenceCodingAdapter(), request)

        self.assertEqual(execution.status, "completed")
        case_results = execution.benchmark_results["coding_static_repair_v1"]["case_results"]
        clamp_result = next(item for item in case_results if item["case_id"] == "coding-static-clamp-score")
        self.assertEqual(clamp_result["state"], "scored")
        self.assertEqual(clamp_result["error_class"], "malformed_output")
        self.assertEqual(clamp_result["score"], 0.0)

    def test_native_coding_static_rejects_multiple_python_fences(self):
        class _MultipleFenceCodingAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "clamp_score" in prompt:
                    return {
                        "text": (
                            "```python\n"
                            "pass\n"
                            "```\n"
                            "```python\n"
                            "def clamp_score(value):\n"
                            "    if value < 0:\n"
                            "        return 0\n"
                            "    if value > 1:\n"
                            "        return 1\n"
                            "    return value\n"
                            "```"
                        ),
                        "status": "completed",
                        "error": None,
                    }
                return _CodingStaticPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["coding_static_repair_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_MultipleFenceCodingAdapter(), request)

        self.assertEqual(execution.status, "completed")
        case_results = execution.benchmark_results["coding_static_repair_v1"]["case_results"]
        clamp_result = next(item for item in case_results if item["case_id"] == "coding-static-clamp-score")
        self.assertEqual(clamp_result["state"], "scored")
        self.assertEqual(clamp_result["error_class"], "malformed_output")
        self.assertEqual(clamp_result["score"], 0.0)

    def test_execute_native_reasoning_exact_answer_scores_without_docker(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_ReasoningPassingAdapter(), request)

        container_mock.assert_not_called()
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.score_details["observed_weighted_score"], 1.0)
        self.assertEqual(execution.score_details["coverage"]["coverage_fraction"], 0.2)
        result = execution.benchmark_results["reasoning_exact_answer_v1"]
        self.assertEqual(result["primary_metric"]["name"], "exact_answer_accuracy")
        self.assertEqual(result["metrics"]["correct_count"], result["metrics"]["total_count"])
        self.assertEqual(result["primary_metric_uncertainty"]["observation_count"], 3)
        self.assertEqual(result["primary_metric_uncertainty"]["lower_bound"], 0.438503)
        capability_run_path = execution.artifacts["reasoning_exact_answer_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["lane"], "decision")
        self.assertEqual(artifact["evidence"]["surface"], "local_reasoning_capability")
        self.assertEqual(artifact["evidence"]["grade"], "thin_local_sample")
        self.assertEqual(artifact["evidence"]["confidence_label"], "thin_local_sample")
        self.assertTrue(artifact["evidence"]["experimental"])
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 1.0)
        self.assertEqual(
            artifact["summary"]["score_uncertainty"],
            result["primary_metric_uncertainty"],
        )
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored"})
        self.assertEqual(artifact["protocol"]["scorer_type"], "exact_match")
        self.assertEqual(artifact["protocol"]["scoring_policy"], "deterministic_exact_answer_v1")
        self.assertIn("This is not a global reasoning or intelligence score.", artifact["claim_boundary"]["unsupported_claims"])

    def test_native_reasoning_exact_answer_preserves_generation_failure_as_partial(self):
        class _PartiallyFailingReasoningAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                if "How many blue tokens" in prompt:
                    raise RuntimeError("native reasoning generation failed")
                return _ReasoningPassingAdapter().generate_text(request, prompt, max_tokens)

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._run_capability_container") as container_mock:
            execution = execute_capability_suite(_PartiallyFailingReasoningAdapter(), request)

        container_mock.assert_not_called()
        self.assertEqual(execution.status, "partial")
        result = execution.benchmark_results["reasoning_exact_answer_v1"]
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["generation_failure_severity"], "partial")
        self.assertEqual(
            result["primary_metric_uncertainty"]["excluded_unscored_count"], 1
        )
        capability_run_path = execution.artifacts["reasoning_exact_answer_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["state"], "partial")
        self.assertEqual({task["state"] for task in artifact["tasks"]}, {"scored", "failed"})
        self.assertEqual({task["error_class"] for task in artifact["tasks"] if task["state"] == "failed"}, {"generation_failed"})
        self.assertIn("partial generation failures", artifact["claim_boundary"]["supported_claims"][0])

    def test_reasoning_constraint_stress_reports_balanced_diagnostic_slices(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["reasoning_constraint_stress_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with self.assertRaisesRegex(
            ValueError,
            "^benchmark_quarantined:reasoning_constraint_stress_v1:"
            "legacy_direct_no_think_v1_no_capability_validity_evidence$",
        ):
            execute_capability_suite(object(), request)

    def test_summary_excludes_injected_quarantined_execution_evidence(self):
        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="reasoning",
            suite_id=None,
            suite_ids=[],
            benchmark_tier="canary",
            benchmark_group_ids=[],
            benchmark_check_ids=["reasoning_constraint_stress_v1"],
            components=["Reasoning constraint stress"],
            score=1.0,
            score_method="forged",
            component_scores={"reasoning_constraint_stress_v1": 1.0},
            confidence=1.0,
            status="completed",
            benchmark_results={
                "reasoning_constraint_stress_v1": {
                    "benchmark_id": "reasoning_constraint_stress_v1",
                    "status": "completed",
                    "primary_metric": {"name": "constraint_accuracy", "value": 1.0},
                }
            },
            artifacts={
                "reasoning_constraint_stress_v1": {
                    "capability_run_path": "/private/quarantined.json"
                }
            },
            score_details={"score_ready": True, "score": 1.0},
            task_performance={
                "phase_timings": {
                    "benchmarks": {"reasoning_constraint_stress_v1": {"total_wall_seconds": 1.0}}
                }
            },
        )

        summary = summarize_capability_execution(request, execution)

        self.assertEqual(summary["selected_benchmark_check_ids"], [])
        self.assertEqual(summary["benchmark_results"], {})
        self.assertEqual(summary["capability_component_scores"], {})
        self.assertEqual(summary["capability_artifacts"], {})
        self.assertEqual(summary["task_performance"], {})
        self.assertEqual(summary["capability_component_reports"], [])
        self.assertIsNone(summary["capability_score"])
        self.assertNotEqual(summary["capability_score_method"], "forged")
        self.assertIsNone(summary["capability_confidence"])
        self.assertEqual(summary["capability_status"], "not_comparable")
        self.assertEqual(summary["capability_run_count"], 0)
        self.assertIn(
            "quarantined_benchmark_evidence_excluded",
            summary["capability_reason_codes"],
        )
        self.assertNotIn(
            "reasoning_constraint_stress_v1", json.dumps(summary, sort_keys=True)
        )

    def test_legacy_stress_scorer_remains_available_for_forensic_fixture_checks(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_constraint_stress_v1"]
        cases = _native_benchmark_cases(spec)[:24]
        benchmark_dir = os.path.join(self.tempdir, "legacy-stress")
        os.makedirs(benchmark_dir)
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case) + "\n")
        with open(os.path.join(benchmark_dir, "predictions.jsonl"), "w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(
                    json.dumps(
                        {
                            "case_id": case["case_id"],
                            "generation_status": "completed",
                            "completion": case["expected_answers"][0],
                        }
                    )
                    + "\n"
                )

        result = _evaluate_native_benchmark(spec, benchmark_dir)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["metrics"]["total_count"], 24)
        self.assertEqual(
            {key: value["total_count"] for key, value in result["metrics"]["category_metrics"].items()},
            {
                "arrangement_counting": 4,
                "dependency_planning": 4,
                "graph_planning": 4,
                "modular_reasoning": 4,
                "set_reasoning": 4,
                "state_tracking": 4,
            },
        )
        self.assertEqual(
            set(result["metrics"]["structural_tier_metrics"]),
            {"foundation", "intermediate", "hard", "stress"},
        )

    def test_native_exact_answer_misses_are_scored_and_budget_exhaustion_is_distinct(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_exact_answer_v1"]
        cases = _native_benchmark_cases(spec) + [
            {
                "case_id": "reasoning-exact-diagnostic-correct",
                "task_id": "reasoning_exact_answer_v1/diagnostic-correct",
                "prompt": "Answer only the number. What is 3 + 4?",
                "expected_answers": ["7"],
            },
            {
                "case_id": "reasoning-exact-diagnostic-exhausted-correct",
                "task_id": "reasoning_exact_answer_v1/diagnostic-exhausted-correct",
                "prompt": "Answer only the number. What is 3 + 4?",
                "expected_answers": ["7"],
            },
        ]
        benchmark_dir = os.path.join(self.tempdir, "exact-answer-diagnostics")
        os.makedirs(benchmark_dir)
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case) + "\n")
        predictions = [
            {
                "case_id": cases[0]["case_id"],
                "generation_status": "completed",
                "completion": "yes",
                "output_token_budget": 64,
                "output_tokens": 1,
                "natural_stop": True,
                "token_budget_exhausted": False,
                "stop_type": "stop",
            },
            {
                "case_id": cases[1]["case_id"],
                "generation_status": "completed",
                "completion": "Either 6 or 7.",
                "output_token_budget": 64,
                "output_tokens": 5,
                "natural_stop": True,
                "token_budget_exhausted": False,
                "stop_type": "stop",
            },
            {
                "case_id": cases[2]["case_id"],
                "generation_status": "completed",
                "completion": "<think>unfinished",
                "output_token_budget": 64,
                "output_tokens": 64,
                "natural_stop": False,
                "token_budget_exhausted": True,
                "stop_type": "length",
            },
            {
                "case_id": cases[3]["case_id"],
                "generation_status": "completed",
                "completion": "7",
                "output_token_budget": 64,
                "output_tokens": 1,
                "natural_stop": True,
                "token_budget_exhausted": False,
                "stop_type": "stop",
            },
            {
                "case_id": cases[4]["case_id"],
                "generation_status": "completed",
                "completion": "7",
                "output_token_budget": 1,
                "output_tokens": 1,
                "natural_stop": False,
                "token_budget_exhausted": True,
                "stop_type": "length",
            },
        ]
        with open(os.path.join(benchmark_dir, "predictions.jsonl"), "w", encoding="utf-8") as handle:
            for prediction in predictions:
                handle.write(json.dumps(prediction) + "\n")

        result = _evaluate_native_benchmark(spec, benchmark_dir)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["metrics"]["correct_count"], 1)
        self.assertEqual(result["metrics"]["total_count"], 5)
        self.assertEqual(result["metrics"]["malformed_output_count"], 1)
        self.assertEqual(result["metrics"]["model_output_diagnostic_count"], 3)
        self.assertEqual(result["metrics"]["token_budget_exhaustion_count"], 2)
        rows = {item["case_id"]: item for item in result["case_results"]}
        self.assertEqual(rows[cases[0]["case_id"]]["error_class"], None)
        self.assertTrue(rows[cases[0]["case_id"]]["format_valid"])
        self.assertEqual(rows[cases[1]["case_id"]]["error_class"], "malformed_output")
        self.assertFalse(rows[cases[1]["case_id"]]["format_valid"])
        self.assertEqual(rows[cases[2]["case_id"]]["error_class"], "token_budget_exhausted")
        self.assertFalse(rows[cases[2]["case_id"]]["format_valid"])
        self.assertEqual(rows[cases[4]["case_id"]]["error_class"], "token_budget_exhausted")
        self.assertEqual(rows[cases[4]["case_id"]]["score"], 0.0)
        self.assertFalse(rows[cases[4]["case_id"]]["format_valid"])

        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="standard",
            use_case="reasoning",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        artifact_path = _write_native_capability_run_artifact(
            request,
            spec,
            benchmark_dir,
            cases,
            predictions,
            {**result, "task_performance": {}},
        )
        with open(artifact_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["passed_count"], 1)
        self.assertEqual(artifact["summary"]["failed_count"], 4)
        self.assertEqual(artifact["summary"]["partial_count"], 0)
        self.assertEqual(artifact["summary"]["model_output_diagnostic_count"], 3)

    def test_native_generation_failures_are_excluded_from_stress_score_population(self):
        spec = CAPABILITY_BENCHMARKS["reasoning_constraint_stress_v1"]
        cases = _native_benchmark_cases(spec)[:24]
        benchmark_dir = os.path.join(self.tempdir, "legacy-stress-partial")
        os.makedirs(benchmark_dir)
        with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case) + "\n")
        predictions = []
        for index, case in enumerate(cases):
            predictions.append(
                {
                    "case_id": case["case_id"],
                    "generation_status": "failed" if index == 0 else "completed",
                    "completion": None if index == 0 else case["expected_answers"][0],
                    "generation_error": "stress generation failed" if index == 0 else None,
                }
            )
        with open(os.path.join(benchmark_dir, "predictions.jsonl"), "w", encoding="utf-8") as handle:
            for prediction in predictions:
                handle.write(json.dumps(prediction) + "\n")

        result = _evaluate_native_benchmark(spec, benchmark_dir)

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["primary_metric"]["value"], 1.0)
        self.assertEqual(result["metrics"]["correct_count"], 23)
        self.assertEqual(result["metrics"]["total_count"], 23)
        self.assertEqual(result["metrics"]["category_metrics"]["state_tracking"]["total_count"], 3)
        failed_rows = [row for row in result["case_results"] if row["state"] == "failed"]
        self.assertEqual(len(failed_rows), 1)
        self.assertIsNone(failed_rows[0]["score"])
        self.assertEqual(failed_rows[0]["error_class"], "generation_failed")

    def test_task_completion_metadata_rates_ignore_unknown_values(self):
        summary = _summarize_task_performance_rows(
            [
                {
                    "generation_status": "completed",
                    "natural_stop": True,
                    "token_budget_exhausted": False,
                },
                {
                    "generation_status": "completed",
                    "natural_stop": None,
                    "token_budget_exhausted": None,
                },
                {
                    "generation_status": "completed",
                    "natural_stop": False,
                    "token_budget_exhausted": True,
                },
            ]
        )

        self.assertEqual(summary["natural_stop_count"], 1)
        self.assertEqual(summary["natural_stop_reported_count"], 2)
        self.assertEqual(summary["natural_stop_rate"], 0.5)
        self.assertEqual(summary["token_budget_exhaustion_count"], 1)
        self.assertEqual(summary["token_budget_exhaustion_reported_count"], 2)
        self.assertEqual(summary["token_budget_exhaustion_rate"], 0.5)

    def test_task_completion_metadata_rates_are_null_when_unreported(self):
        summary = _summarize_task_performance_rows(
            [
                {"generation_status": "completed"},
                {
                    "generation_status": "failed",
                    "natural_stop": None,
                    "token_budget_exhausted": None,
                },
            ]
        )

        self.assertEqual(summary["natural_stop_count"], 0)
        self.assertEqual(summary["natural_stop_reported_count"], 0)
        self.assertIsNone(summary["natural_stop_rate"])
        self.assertEqual(summary["token_budget_exhaustion_count"], 0)
        self.assertEqual(summary["token_budget_exhaustion_reported_count"], 0)
        self.assertIsNone(summary["token_budget_exhaustion_rate"])

    def test_task_completion_metadata_zero_exhaustion_uses_reported_denominator(self):
        summary = _summarize_task_performance_rows(
            [
                {
                    "generation_status": "completed",
                    "natural_stop": True,
                    "token_budget_exhausted": False,
                },
                {
                    "generation_status": "completed",
                    "natural_stop": True,
                    "token_budget_exhausted": False,
                },
                {"generation_status": "failed"},
            ]
        )

        self.assertEqual(summary["token_budget_exhaustion_count"], 0)
        self.assertEqual(summary["token_budget_exhaustion_reported_count"], 2)
        self.assertEqual(summary["token_budget_exhaustion_rate"], 0.0)

    def test_native_reasoning_exact_answer_extracts_common_answer_formats(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_ReasoningFormattedAnswerAdapter(), request)

        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.score_details["observed_weighted_score"], 1.0)
        result = execution.benchmark_results["reasoning_exact_answer_v1"]
        self.assertEqual(result["metrics"]["correct_count"], result["metrics"]["total_count"])

    def test_native_reasoning_exact_answer_rejects_ambiguous_answers(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["reasoning_exact_answer_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        execution = execute_capability_suite(_ReasoningAmbiguousAnswerAdapter(), request)

        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.score_details["observed_weighted_score"], 0.0)
        result = execution.benchmark_results["reasoning_exact_answer_v1"]
        self.assertEqual(result["metrics"]["correct_count"], 0)
        self.assertEqual(result["metrics"]["total_count"], 3)
        self.assertEqual(result["metrics"]["malformed_output_count"], 3)
        self.assertEqual(result["metrics"]["format_invalid_count"], 3)
        self.assertEqual(result["metrics"]["model_output_diagnostic_count"], 3)
        self.assertTrue(
            all(item["format_valid"] is False for item in result["case_results"])
        )
        capability_run_path = execution.artifacts["reasoning_exact_answer_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["passed_count"], 0)
        self.assertEqual(artifact["summary"]["failed_count"], 3)
        self.assertEqual(artifact["summary"]["partial_count"], 0)
        self.assertTrue(
            all(task["state"] == "scored" and task["score"] == 0.0 for task in artifact["tasks"])
        )

    def test_execute_capability_suite_aggregates_primary_scores(self):
        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"case_id": "case-1", "task_id": "Task/1", "prompt": "Write code"}) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            score = 0.8 if spec.benchmark_id == "evalplus_humaneval" else 0.6
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": spec.primary_metric_name, "value": score},
                "metrics": {spec.primary_metric_name: score},
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="gold",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_FakeAdapter(), request)
        self.assertEqual(execution.status, "completed")
        self.assertAlmostEqual(execution.score, 0.729412)
        self.assertEqual(execution.score_method, "weighted_primary_metric_v2")
        self.assertEqual(execution.score_details["score_version"], "local_coding_score_v2")
        self.assertEqual(execution.score_details["coverage"]["coverage_fraction"], 0.85)
        self.assertEqual(execution.confidence, None)
        self.assertEqual(
            execution.score_details["confidence_basis"]["calibration_status"],
            "not_psychometrically_calibrated",
        )
        self.assertEqual(execution.component_scores["evalplus_humaneval"], 0.8)
        self.assertEqual(execution.component_scores["evalplus_mbpp"], 0.6)
        self.assertIn("evalplus_humaneval", execution.benchmark_results)
        self.assertTrue(os.path.exists(os.path.join(self.tempdir, "artifacts", "capability", "evalplus_humaneval", "predictions.jsonl")))
        self.assertIn("capability_run_path", execution.artifacts["evalplus_humaneval"])
        self.assertIn("capability_run_path", execution.artifacts["evalplus_mbpp"])

    def test_execute_repository_edit_normalizes_model_output_and_runtime_failures(self):
        module_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "..",
                "containers",
                "capability-repo-edit",
                "runner.py",
            )
        )
        module_spec = importlib.util.spec_from_file_location(
            "repository_edit_integration_runner_test_module", module_path
        )
        repository_edit_runner = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(repository_edit_runner)
        fixtures = [
            {
                "task_id": str(index),
                "category": "repair",
                "issue": "Fix it.",
                "editable_files": ["value.py"],
                "files": {"value.py": "def value():\n    return 0\n"},
                "tests": {"tests/test_value.py": "# hidden\n"},
            }
            for index in range(4)
        ]
        cases = [repository_edit_runner._public_case(fixture) for fixture in fixtures]
        predictions = [
            {"task_id": cases[0]["task_id"], "generation_status": "completed", "completion": "passing patch"},
            {
                "task_id": cases[1]["task_id"],
                "generation_status": "failed",
                "generation_failure_kind": "model_output",
                "completion": "",
            },
            {"task_id": cases[2]["task_id"], "generation_status": "completed", "completion": "passing patch"},
            {
                "task_id": cases[3]["task_id"],
                "generation_status": "failed",
                "generation_failure_kind": "runtime",
                "completion": "",
            },
        ]
        def fake_score(_fixture, completion):
            return {
                "passed": bool(completion),
                "failure_class": None if completion else "malformed_patch",
            }

        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(repository_edit_runner._benchmark_metadata(fixtures), handle)

        def fake_evaluate(spec, benchmark_dir, expected_count):
            self.assertEqual(expected_count, 2)
            with mock.patch.object(
                repository_edit_runner, "_load_fixtures", return_value=fixtures
            ), mock.patch.object(
                repository_edit_runner, "_score_patch", side_effect=fake_score
            ), mock.patch.object(
                repository_edit_runner, "_validate_case_manifest", return_value=None
            ):
                repository_edit_runner.evaluate(benchmark_dir, expected_count=4)
            with open(
                os.path.join(benchmark_dir, "summary.json"), encoding="utf-8"
            ) as handle:
                return json.load(handle)

        request = RunRequest(
            model="fixture/model",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["repository_edit_smoke_v1"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._generate_predictions", return_value=predictions):
                with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                    with mock.patch("infergrade.capabilities.container_image_identity", return_value={}):
                        execution = execute_capability_suite(_FakeAdapter(), request)

        result = execution.benchmark_results["repository_edit_smoke_v1"]
        self.assertEqual(execution.status, "partial")
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["metrics"]["total_count"], 3)
        self.assertEqual(result["generation_failure_count"], 2)
        self.assertEqual(result["model_output_failure_count"], 1)
        self.assertEqual(result["unscored_generation_failure_count"], 1)
        self.assertEqual(result["completed_cases"], 2)
        self.assertEqual(result["total_cases"], 4)
        with open(
            execution.artifacts["repository_edit_smoke_v1"]["predictions_path"],
            encoding="utf-8",
        ) as handle:
            written_predictions = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(
            {
                row["task_id"]: row.get("generation_failure_kind")
                for row in written_predictions
                if row.get("generation_status") == "failed"
            },
            {
                cases[1]["task_id"]: "model_output",
                cases[3]["task_id"]: "runtime",
            },
        )
        with open(
            execution.artifacts["repository_edit_smoke_v1"]["capability_run_path"],
            encoding="utf-8",
        ) as handle:
            artifact = json.load(handle)
        artifact_summary = artifact["summary"]
        self.assertEqual(artifact_summary["state"], "partial")
        self.assertEqual(artifact_summary["passed_count"], 2)
        self.assertEqual(artifact_summary["failed_count"], 1)
        self.assertEqual(artifact_summary["partial_count"], 1)
        self.assertEqual(
            artifact_summary["passed_count"]
            + artifact_summary["failed_count"]
            + artifact_summary["partial_count"],
            len(cases),
        )
        tasks = {task["task_id"]: task for task in artifact["tasks"]}
        self.assertEqual(tasks[cases[1]["task_id"]]["state"], "scored")
        self.assertEqual(tasks[cases[1]["task_id"]]["score"], 0.0)
        self.assertEqual(tasks[cases[1]["task_id"]]["error_class"], "model_output")
        self.assertEqual(tasks[cases[3]["task_id"]]["state"], "partial")
        self.assertIsNone(tasks[cases[3]["task_id"]]["score"])
        self.assertEqual(tasks[cases[3]["task_id"]]["error_class"], "runtime")
        self.assertEqual(
            len([task for task in artifact["tasks"] if task["state"] == "scored"]),
            3,
        )
        self.assertEqual(
            len([task for task in artifact["tasks"] if task["state"] == "failed"]),
            0,
        )
        with open(
            execution.artifacts["_summary"]["capability_summary_path"],
            encoding="utf-8",
        ) as handle:
            capability_summary = json.load(handle)
        pointer = next(
            item
            for item in capability_summary["capability_artifacts"]
            if item.get("benchmark_id") == "repository_edit_smoke_v1"
        )
        self.assertEqual(pointer["failure_count"], 0)
        self.assertEqual(pointer["partial_count"], 1)
        self.assertEqual(pointer["repeatability"]["failure_rate"], 0.25)

    def test_evalplus_case_scoring_policy_separates_protocols_for_the_same_image(self):
        def identity(benchmark_id, policy):
            return _case_benchmark_protocol_identity(
                CAPABILITY_BENCHMARKS[benchmark_id],
                [{"case_id": "fixture", "task_id": "fixture", "prompt": "Write add.", "entry_point": "add"}],
                [],
                {"scoring_policy": policy, "container_runtime": {"container_image_id": "sha256:" + "a" * 64}},
                {"score_policy_id": "coding_primary_pass_at_1_normalized_v2", "execution_pattern": "case_based"},
            )

        for benchmark_id in ("evalplus_humaneval", "evalplus_mbpp"):
            with self.subTest(benchmark_id=benchmark_id):
                old = identity(benchmark_id, "evalplus_pass_at_1_normalized_v2")
                new = identity(benchmark_id, "evalplus_pass_at_1_plus_conjunction_v3")
                for key in ("input_identity_sha256", "generation_identity_sha256"):
                    self.assertEqual(old[key], new[key])
                for key in ("scoring_identity_sha256", "fingerprint_sha256"):
                    self.assertNotEqual(old[key], new[key])

    def test_execute_evalplus_humaneval_emits_valid_reference_capability_run_artifact(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {"case_id": "HumanEval/0", "task_id": "HumanEval/0", "prompt": "Write add.", "entry_point": "add"},
                {"case_id": "HumanEval/1", "task_id": "HumanEval/1", "prompt": "Write sub.", "entry_point": "sub"},
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "evalplus_humaneval",
                        "dataset": "humaneval",
                        "case_count": 2,
                        "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                        "sample_policy": "humaneval_first_2_from_evalplus_revision",
                    },
                    handle,
                )

        def fake_evaluate(spec, benchmark_dir, expected_count):
            with open(os.path.join(benchmark_dir, "predictions.jsonl"), "r", encoding="utf-8") as handle:
                predictions = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(predictions), 2)
            return {
                "benchmark_id": "evalplus_humaneval",
                "display_name": "EvalPlus HumanEval+",
                "status": "completed",
                "dataset": "humaneval",
                "case_count": 2,
                "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                "sample_policy": "humaneval_first_2_from_evalplus_revision",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": "pass_at_1_plus", "value": 0.5},
                "metrics": {
                    "pass_at_1_base": 1.0,
                    "pass_at_1_plus": 0.5,
                    "passed_count": 1,
                    "failed_count": 1,
                },
                "case_results": [
                    {
                        "task_id": "HumanEval/0",
                        "base_passed": True,
                        "plus_passed": True,
                        "passed": True,
                        "failure_class": None,
                    },
                    {
                        "task_id": "HumanEval/1",
                        "base_passed": True,
                        "plus_passed": False,
                        "passed": False,
                        "failure_class": "test_failed",
                    },
                ],
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["evalplus_humaneval"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_FakeAdapter(), request)

        capability_run_path = execution.artifacts["evalplus_humaneval"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["lane"], "reference")
        self.assertEqual(artifact["evidence"]["surface"], "local_coding_capability")
        self.assertEqual(artifact["evidence"]["confidence_label"], "sampled_reference")
        self.assertEqual(artifact["protocol"]["dataset_revision"], "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e")
        self.assertEqual(artifact["protocol"]["sample_policy"], "humaneval_first_2_from_evalplus_revision")
        self.assertEqual(artifact["protocol"]["scorer_type"], "unit_test")
        self.assertEqual(artifact["protocol"]["prompt_version"], "evalplus_humaneval_prompt_v2")
        self.assertEqual(artifact["protocol"]["completion_normalization_policy"], "evalplus_code_completion_v1")
        self.assertEqual(artifact["protocol"]["scoring_policy"], "evalplus_pass_at_1_normalized_v2")
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 0.5)
        tasks = {task["task_id"]: task for task in artifact["tasks"]}
        self.assertEqual(tasks["HumanEval/0"]["score"], 1.0)
        self.assertEqual(tasks["HumanEval/1"]["score"], 0.0)
        self.assertEqual(tasks["HumanEval/1"]["error_class"], "test_failed")
        self.assertIn("eval_results.json", artifact["artifacts"]["scoring_outputs"])
        self.assertIn("This is not gold evidence.", artifact["claim_boundary"]["unsupported_claims"])

        summary_path = execution.artifacts["_summary"]["capability_summary_path"]
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        coding = next(item for item in summary["surfaces"] if item["surface"] == "local_coding_capability")
        self.assertEqual(coding["state"], "scored")
        self.assertEqual(coding["lane"], "reference")
        self.assertEqual(coding["confidence_label"], "sampled_reference")

    def test_evalplus_model_output_normalization_failure_scores_wrong_without_suppressing_score(self):
        class _OneMalformedAnswerAdapter(object):
            def __init__(self):
                self.calls = 0

            def generate_text(self, request, prompt, max_tokens):
                self.calls += 1
                text = "    return 1" if self.calls == 1 else "```python\n    return 2"
                return {"text": text, "status": "completed", "error": None}

        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {"case_id": "HumanEval/0", "task_id": "HumanEval/0", "prompt": "def one():\n", "entry_point": "one"},
                {"case_id": "HumanEval/1", "task_id": "HumanEval/1", "prompt": "def two():\n", "entry_point": "two"},
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            with open(os.path.join(benchmark_dir, "predictions.jsonl"), "r", encoding="utf-8") as handle:
                predictions = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(predictions[0]["generation_status"], "completed")
            self.assertEqual(predictions[1]["generation_status"], "failed")
            self.assertEqual(predictions[1]["generation_failure_kind"], "model_output")
            return {
                "benchmark_id": "evalplus_humaneval",
                "display_name": "EvalPlus HumanEval+",
                "status": "completed",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": "pass_at_1_plus", "value": 0.5},
                "metrics": {"pass_at_1_plus": 0.5, "passed_count": 1, "failed_count": 1},
                "case_results": [
                    {"task_id": "HumanEval/0", "passed": True, "failure_class": None},
                    {"task_id": "HumanEval/1", "passed": False, "failure_class": "invalid_completion"},
                ],
            }

        request = RunRequest(
            model="deepreinforce-ai/Ornith-1.0-9B",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["evalplus_humaneval"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_OneMalformedAnswerAdapter(), request)

        result = execution.benchmark_results["evalplus_humaneval"]
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.component_scores["evalplus_humaneval"], 0.5)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["generation_failure_count"], 1)
        self.assertEqual(result["model_output_failure_count"], 1)
        self.assertEqual(result["unscored_generation_failure_count"], 0)
        self.assertEqual(result["unscored_generation_failure_severity"], "none")
        self.assertIn("scored as wrong", result["warning"])

    def test_execute_evalplus_mbpp_emits_valid_reference_capability_run_artifact(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {"case_id": "Mbpp/1", "task_id": "Mbpp/1", "prompt": "Write helper.", "entry_point": "helper"},
                {"case_id": "Mbpp/2", "task_id": "Mbpp/2", "prompt": "Write sorter.", "entry_point": "sorter"},
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "evalplus_mbpp",
                        "dataset": "mbpp",
                        "case_count": 2,
                        "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                        "sample_policy": "mbpp_first_2_from_evalplus_revision",
                    },
                    handle,
                )

        def fake_evaluate(spec, benchmark_dir, expected_count):
            with open(os.path.join(benchmark_dir, "predictions.jsonl"), "r", encoding="utf-8") as handle:
                predictions = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(predictions), 2)
            return {
                "benchmark_id": "evalplus_mbpp",
                "display_name": "EvalPlus MBPP+",
                "status": "completed",
                "dataset": "mbpp",
                "case_count": 2,
                "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                "sample_policy": "mbpp_first_2_from_evalplus_revision",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": "pass_at_1_plus", "value": 0.5},
                "metrics": {
                    "pass_at_1_base": 0.5,
                    "pass_at_1_plus": 0.5,
                    "passed_count": 1,
                    "failed_count": 1,
                },
                "case_results": [
                    {
                        "task_id": "Mbpp/1",
                        "base_passed": True,
                        "plus_passed": True,
                        "passed": True,
                        "failure_class": None,
                    },
                    {
                        "task_id": "Mbpp/2",
                        "base_passed": False,
                        "plus_passed": False,
                        "passed": False,
                        "failure_class": "test_failed",
                    },
                ],
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["evalplus_mbpp"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_FakeAdapter(), request)

        capability_run_path = execution.artifacts["evalplus_mbpp"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["lane"], "reference")
        self.assertEqual(artifact["evidence"]["surface"], "local_coding_capability")
        self.assertEqual(artifact["evidence"]["confidence_label"], "sampled_reference")
        self.assertEqual(artifact["protocol"]["dataset"], "mbpp")
        self.assertEqual(artifact["protocol"]["dataset_revision"], "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e")
        self.assertEqual(artifact["protocol"]["sample_policy"], "mbpp_first_2_from_evalplus_revision")
        self.assertEqual(artifact["protocol"]["prompt_version"], "evalplus_mbpp_prompt_v2")
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 0.5)
        tasks = {task["task_id"]: task for task in artifact["tasks"]}
        self.assertEqual(tasks["Mbpp/1"]["score"], 1.0)
        self.assertEqual(tasks["Mbpp/2"]["score"], 0.0)
        self.assertEqual(tasks["Mbpp/2"]["error_class"], "test_failed")
        self.assertEqual(tasks["Mbpp/2"]["entry_point"], "sorter")
        self.assertIn("samples.jsonl", artifact["artifacts"]["raw_outputs"])
        self.assertIn("eval_results.json", artifact["artifacts"]["scoring_outputs"])
        self.assertIn("mbpp_override.jsonl", artifact["artifacts"]["supporting_files"])
        self.assertIn("This is not gold evidence.", artifact["claim_boundary"]["unsupported_claims"])

    def test_evalplus_artifact_preserves_generation_malformed_and_status_failure_states(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {"case_id": "HumanEval/0", "task_id": "HumanEval/0", "prompt": "Passing task", "entry_point": "ok"},
                {"case_id": "HumanEval/1", "task_id": "HumanEval/1", "prompt": "Malformed task", "entry_point": "bad"},
                {"case_id": "HumanEval/2", "task_id": "HumanEval/2", "prompt": "Test failure task", "entry_point": "test"},
                {"case_id": "HumanEval/3", "task_id": "HumanEval/3", "prompt": "Timeout task", "entry_point": "timeout"},
                {"case_id": "HumanEval/4", "task_id": "HumanEval/4", "prompt": "Generation task", "entry_point": "gen"},
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "evalplus_humaneval",
                        "dataset": "humaneval",
                        "case_count": 5,
                        "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                        "sample_policy": "humaneval_first_5_from_evalplus_revision",
                    },
                    handle,
                )

        def fake_generate(request, prompt, max_tokens):
            if "Malformed" in prompt:
                return {"text": "", "status": "completed", "error": None}
            if "Generation" in prompt:
                return {"text": "", "status": "failed", "error": "backend stopped"}
            return {"text": "def solution():\n    return 1", "status": "completed", "error": None}

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": "evalplus_humaneval",
                "display_name": "EvalPlus HumanEval+",
                "status": "partial",
                "dataset": "humaneval",
                "case_count": 5,
                "evalplus_revision": "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e",
                "sample_policy": "humaneval_first_5_from_evalplus_revision",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": "pass_at_1_plus", "value": 0.2},
                "metrics": {"pass_at_1_base": 0.2, "pass_at_1_plus": 0.2, "passed_count": 1, "failed_count": 3},
                "case_results": [
                    {"task_id": "HumanEval/0", "base_passed": True, "plus_passed": True, "passed": True},
                    {"task_id": "HumanEval/2", "passed": False, "failure_class": "test_failed"},
                    {"task_id": "HumanEval/3", "passed": False, "failure_class": "timeout"},
                ],
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            backend="llama.cpp",
            tier="canary",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            benchmark_check_ids=["evalplus_humaneval"],
            simulate=False,
        )
        adapter = mock.Mock()
        adapter.generate_text.side_effect = fake_generate
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(adapter, request)

        capability_run_path = execution.artifacts["evalplus_humaneval"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        tasks = {task["task_id"]: task for task in artifact["tasks"]}
        self.assertEqual(tasks["HumanEval/0"]["state"], "scored")
        self.assertEqual(tasks["HumanEval/1"]["state"], "failed")
        self.assertEqual(tasks["HumanEval/1"]["error_class"], "malformed_output")
        self.assertEqual(tasks["HumanEval/2"]["error_class"], "test_failed")
        self.assertEqual(tasks["HumanEval/3"]["error_class"], "timeout")
        self.assertEqual(tasks["HumanEval/4"]["error_class"], "generation_failed")
        self.assertEqual(artifact["summary"]["state"], "partial")

    def test_execute_mmlu_pro_reference_emits_valid_capability_run_artifact(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {
                    "case_id": "mmlu_pro/1",
                    "task_id": "mmlu_pro/1",
                    "category": "math",
                    "prompt": "What is 2 + 2? Final answer letter:",
                    "answer": "D",
                },
                {
                    "case_id": "mmlu_pro/2",
                    "task_id": "mmlu_pro/2",
                    "category": "other",
                    "prompt": "Which option is first? Final answer letter:",
                    "answer": "B",
                },
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "mmlu_pro_reference_v1",
                        "dataset_revision": "54611cde22c74cca43dd78732198de6abe971398",
                        "sample_policy": "category_round_robin_v1",
                        "category_count": 2,
                    },
                    handle,
                )

        def fake_evaluate(spec, benchmark_dir, expected_count):
            with open(os.path.join(benchmark_dir, "predictions.jsonl"), "r", encoding="utf-8") as handle:
                predictions = [json.loads(line) for line in handle if line.strip()]
            case_results = [
                {
                    "case_id": "mmlu_pro/1",
                    "task_id": "mmlu_pro/1",
                    "category": "math",
                    "expected": "D",
                    "predicted": "D",
                    "correct": True,
                },
                {
                    "case_id": "mmlu_pro/2",
                    "task_id": "mmlu_pro/2",
                    "category": "other",
                    "expected": "B",
                    "predicted": "A",
                    "correct": False,
                },
            ]
            self.assertEqual(len(predictions), 2)
            return {
                "benchmark_id": "mmlu_pro_reference_v1",
                "display_name": "MMLU-Pro reference",
                "status": "completed",
                "primary_metric": {"name": "accuracy", "value": 0.5},
                "metrics": {"accuracy": 0.5, "correct_count": 1, "total_count": 2, "invalid_count": 0},
                "category_metrics": {
                    "math": {"accuracy": 1.0, "correct_count": 1, "total_count": 1},
                    "other": {"accuracy": 0.0, "correct_count": 0, "total_count": 1},
                },
                "case_results": case_results,
                "scoring_policy": "exact_multiple_choice_letter_accuracy_v4",
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=self.tempdir,
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                with mock.patch(
                    "infergrade.capabilities.container_image_identity",
                    return_value={
                        "container_image": "ghcr.io/bfogels/infergrade-mmlu-pro:%s" % __version__,
                        "container_image_id": "sha256:scorer",
                        "container_repo_digests": ["ghcr.io/bfogels/infergrade-mmlu-pro@sha256:scorer"],
                    },
                ):
                    execution = execute_capability_suite(_MmluProAdapter(), request)

        capability_run_path = execution.artifacts["mmlu_pro_reference_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["evidence"]["lane"], "reference")
        self.assertEqual(artifact["evidence"]["confidence_label"], "sampled_reference")
        self.assertEqual(artifact["evidence"]["surface"], "local_reasoning_capability")
        self.assertEqual(artifact["protocol"]["dataset_revision"], "54611cde22c74cca43dd78732198de6abe971398")
        self.assertEqual(artifact["protocol"]["scorer_type"], "multiple_choice")
        self.assertEqual(artifact["summary"]["state"], "scored")
        self.assertEqual(artifact["summary"]["score"], 0.5)
        self.assertEqual(artifact["summary"]["category_metrics"]["math"]["accuracy"], 1.0)
        self.assertEqual(artifact["subject"]["runtime"]["container_image_id"], "sha256:scorer")
        self.assertEqual(artifact["subject"]["runtime"]["container_repo_digests"], ["ghcr.io/bfogels/infergrade-mmlu-pro@sha256:scorer"])
        self.assertEqual(execution.benchmark_results["mmlu_pro_reference_v1"]["container_runtime"]["container_image_id"], "sha256:scorer")
        sandbox = execution.benchmark_results["mmlu_pro_reference_v1"]["container_runtime"]["sandbox_policy"]
        self.assertEqual(sandbox["policy_version"], "capability_container_isolation_v1")
        self.assertEqual(sandbox["network"], "none")
        self.assertTrue(sandbox["read_only_root"])
        self.assertEqual(sandbox["memory_limit"], "4g")
        self.assertEqual(artifact["subject"]["runtime"]["sandbox_policy"], sandbox)
        self.assertEqual([task["score"] for task in artifact["tasks"]], [1.0, 0.0])
        self.assertIn("This is not public leaderboard evidence.", artifact["claim_boundary"]["unsupported_claims"])

        summary_path = execution.artifacts["_summary"]["capability_summary_path"]
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        reasoning = next(item for item in summary["surfaces"] if item["surface"] == "local_reasoning_capability")
        self.assertEqual(reasoning["state"], "scored")
        self.assertEqual(reasoning["lane"], "reference")
        self.assertEqual(reasoning["confidence_label"], "sampled_reference")

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="gemma4")
    def test_mmlu_protocol_canary_recovers_budget_then_reuses_it(self, _architecture_mock):
        class _RecoveringAdapter(object):
            def __init__(self):
                self.max_tokens = []

            def generate_text(self, request, prompt, max_tokens):
                self.max_tokens.append(max_tokens)
                if len(self.max_tokens) == 1:
                    return {
                        "text": "<|channel|>analysis without a final answer",
                        "status": "completed",
                        "output_tokens": 64,
                        "token_budget_exhausted": True,
                    }
                return {"text": "B", "status": "completed", "output_tokens": 1}

        adapter = _RecoveringAdapter()
        request = RunRequest(
            model="google/gemma-4-12b",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        cases = [
            {"case_id": "mmlu/1", "task_id": "mmlu/1", "prompt": "Question one"},
            {"case_id": "mmlu/2", "task_id": "mmlu/2", "prompt": "Question two"},
        ]

        predictions = _generate_predictions(
            adapter,
            request,
            CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"],
            cases,
        )

        self.assertEqual(adapter.max_tokens, [64, 512, 512])
        self.assertEqual(len(predictions), 2)
        self.assertEqual(predictions[0]["direct_answer_protocol_recovery"]["status"], "recovered")
        self.assertNotIn("initial_completion", predictions[0]["direct_answer_protocol_recovery"])

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="qwen3")
    def test_qwen3_mmlu_protocol_canary_uses_direct_answer_recovery(self, _architecture_mock):
        adapter = mock.Mock()
        adapter.generate_text.side_effect = [
            {
                "text": "analysis without a final answer",
                "status": "completed",
                "output_tokens": 64,
                "token_budget_exhausted": True,
            },
            {"text": "C", "status": "completed", "output_tokens": 1},
        ]
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )

        predictions = _generate_predictions(
            adapter,
            request,
            CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"],
            [{"case_id": "mmlu/1", "task_id": "mmlu/1", "prompt": "Question one"}],
        )

        self.assertEqual([call.kwargs["max_tokens"] for call in adapter.generate_text.call_args_list], [64, 512])
        self.assertEqual(predictions[0]["direct_answer_protocol_recovery"]["status"], "recovered")

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="qwen3")
    def test_resume_preserves_mmlu_protocol_canary_and_token_budget(self, _architecture_mock):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        cases = [
            {"case_id": "mmlu/1", "task_id": "mmlu/1", "prompt": "Question one"},
            {"case_id": "mmlu/2", "task_id": "mmlu/2", "prompt": "Question two"},
        ]
        request = RunRequest(
            model="Qwen/Qwen3-4B",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=[spec.benchmark_id],
            output_dir=self.tempdir,
            simulate=False,
        )
        answer = {"text": "C", "status": "completed", "output_tokens": 1}
        malformed = {"text": "analysis only", "status": "completed", "token_budget_exhausted": True}

        def interrupt_after_first_case(event):
            if event["completed_cases"] == 1:
                raise KeyboardInterrupt()

        for first_case, budgets in (([answer], [64, 64]), ([malformed, answer], [64, 512, 512])):
            with self.subTest(budgets=budgets):
                request.resume = False
                adapter = mock.Mock()
                responses = first_case + [malformed, answer]
                adapter.generate_text.side_effect = responses
                continuous = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual([call.kwargs["max_tokens"] for call in adapter.generate_text.call_args_list], budgets)

                adapter.generate_text.reset_mock()
                adapter.generate_text.side_effect = responses
                with self.assertRaises(KeyboardInterrupt):
                    _generate_predictions(adapter, request, spec, cases, progress_callback=interrupt_after_first_case)
                request.resume = True
                resumed = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual([call.kwargs["max_tokens"] for call in adapter.generate_text.call_args_list], budgets)
                self.assertEqual(resumed, continuous)

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="qwen3")
    def test_resume_replays_only_cases_affected_by_a_changed_retry_budget(self, _architecture_mock):
        for check, prefix in (
            ("mmlu_pro_reference_v1", "Answer the following multiple-choice question."),
            ("gpqa_diamond_reference_v1", "Answer the following expert multiple-choice question."),
        ):
            spec = CAPABILITY_BENCHMARKS[check]
            cases = [
                {"case_id": str(i), "task_id": str(i), "prompt": "%s\nCase %d\nFinal answer letter:" % (prefix, i)}
                for i in range(2)
            ]
            for protocol in (None, "llama_cpp_raw_completion_grammar_v1"):
                with self.subTest(check=check, protocol=protocol):
                    request = RunRequest(
                        model="local/test", backend="llama.cpp", tier="canary", execution_mode="local_native",
                        simulate=False, use_case="reasoning", output_dir=self.tempdir,
                    )
                    adapter = mock.Mock()
                    adapter.native_raw_constraint_protocol.return_value = protocol

                    def run(replies, budgets, resume=True):
                        responses = iter(replies)

                        def generate(**kwargs):
                            reply = next(responses)
                            if reply is None:
                                raise RuntimeError("transient failure")
                            result = {"text": reply}
                            if protocol:
                                result.update(constraint_fields(kwargs["answer_constraint"]),
                                              generation_constraint_path=kwargs["constraint_protocol"])
                            return result

                        adapter.generate_text.reset_mock()
                        adapter.generate_text.side_effect = generate
                        request.resume = resume
                        rows = _generate_predictions(adapter, request, spec, cases)
                        self.assertEqual([call.kwargs["max_tokens"] for call in adapter.generate_text.call_args_list], budgets)
                        return rows

                    fresh = run(["...", "A", "A"], [64, 512, 512], resume=False)
                    interrupted = run(["...", None, "B"], [64, 512, 64], resume=False)
                    self.assertEqual(interrupted[0]["generation_status"], "failed")
                    self.assertEqual(run(["...", "A", "A"], [64, 512, 512]), fresh)
                    self.assertEqual(run([], []), fresh)

                    # If the first case succeeds without retry, the 64-token second row is still valid.
                    run(["...", None, "B"], [64, 512, 64], resume=False)
                    self.assertEqual([row["completion"] for row in run(["C"], [64])], ["C", "B"])

                    # A failed replacement must not bring the stale answer back on a second resume.
                    run(["...", None, "B"], [64, 512, 64], resume=False)
                    retry = run(["...", "A", None], [64, 512, 512])
                    self.assertEqual(retry[1]["generation_status"], "failed")
                    self.assertEqual(run(["A"], [512]), fresh)

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="qwen3")
    def test_resume_does_not_apply_a_second_canary_after_an_earlier_case_recovers(self, _architecture_mock):
        cases = [{"case_id": str(i), "task_id": str(i), "prompt": "Question %d" % i} for i in range(2)]
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary", use_case="reasoning",
                             output_dir=self.tempdir, simulate=False)
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        adapter = mock.Mock()
        malformed, answer = {"text": "..."}, {"text": "A"}
        for first_attempts, budget in (([answer], 64), ([malformed, answer], 512)):
            with self.subTest(budget=budget):
                request.resume = False
                adapter.generate_text.side_effect = [RuntimeError("transient failure"), malformed, answer]
                prior = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual(prior[1]["direct_answer_protocol_recovery"]["status"], "recovered")
                request.resume = True
                adapter.generate_text.reset_mock()
                adapter.generate_text.side_effect = first_attempts + [{"text": "C"}]
                resumed = _generate_predictions(adapter, request, spec, cases)
                self.assertEqual(resumed[1]["completion"], "C")
                self.assertEqual(resumed[1]["output_token_budget"], budget)
                self.assertNotIn("direct_answer_protocol_recovery", resumed[1])

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="qwen3")
    def test_resume_rechecks_malformed_ordinary_answer_when_it_becomes_the_canary(self, _architecture_mock):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        cases = [{"case_id": str(i), "task_id": str(i), "prompt": "Question %d" % i} for i in range(2)]
        request = RunRequest(model="local/test", backend="llama.cpp", tier="canary", use_case="reasoning",
                             output_dir=self.tempdir, simulate=False)
        adapter = mock.Mock()
        adapter.generate_text.side_effect = [{"status": "failed"}, {"text": "..."}]
        first = _generate_predictions(adapter, request, spec, cases)
        self.assertNotIn("direct_answer_protocol_recovery", first[1])
        # An exception leaves the canary pending for the next case, unlike a returned failure.
        request.resume = True
        adapter.generate_text.side_effect = [RuntimeError("transient failure"), {"text": "..."}, {"text": "C"}]
        resumed = _generate_predictions(adapter, request, spec, cases)
        self.assertEqual(resumed[1]["completion"], "C")
        self.assertEqual(resumed[1]["output_token_budget"], 512)

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="gemma4")
    def test_mmlu_protocol_canary_fails_fast_when_recovery_cannot_emit_answer(self, _architecture_mock):
        class _BrokenAdapter(object):
            def __init__(self):
                self.calls = 0

            def generate_text(self, request, prompt, max_tokens):
                self.calls += 1
                return {
                    "text": "<|channel|>analysis only",
                    "status": "completed",
                    "output_tokens": max_tokens,
                    "token_budget_exhausted": True,
                }

        adapter = _BrokenAdapter()
        request = RunRequest(
            model="google/gemma-4-12b",
            backend="llama.cpp",
            tier="standard",
            use_case="reasoning",
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        cases = [
            {"case_id": "mmlu/1", "task_id": "mmlu/1", "prompt": "Question one"},
            {"case_id": "mmlu/2", "task_id": "mmlu/2", "prompt": "Question two"},
        ]

        predictions = _generate_predictions(
            adapter,
            request,
            CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"],
            cases,
        )

        self.assertEqual(adapter.calls, 2)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["direct_answer_protocol_recovery"]["status"], "failed")

        request.resume = True
        resumed = _generate_predictions(adapter, request, CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"], cases)
        self.assertEqual(adapter.calls, 2)
        self.assertEqual(resumed, predictions)

    @mock.patch("infergrade.gguf.infer_llama_cpp_architecture", return_value="gemma4")
    def test_gpqa_protocol_canary_fails_fast_when_recovery_cannot_emit_answer(self, _architecture_mock):
        adapter = mock.Mock()
        adapter.generate_text.return_value = {
            "text": "<|channel|>analysis only",
            "status": "completed",
            "output_tokens": 64,
            "token_budget_exhausted": True,
        }
        request = RunRequest(
            model="google/gemma-4-12b",
            backend="llama.cpp",
            tier="standard",
            use_case="reasoning",
            benchmark_check_ids=["gpqa_diamond_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        cases = [
            {"case_id": "gpqa/1", "task_id": "gpqa/1", "prompt": "Question one"},
            {"case_id": "gpqa/2", "task_id": "gpqa/2", "prompt": "Question two"},
        ]

        predictions = _generate_predictions(
            adapter,
            request,
            CAPABILITY_BENCHMARKS["gpqa_diamond_reference_v1"],
            cases,
        )

        self.assertEqual(adapter.generate_text.call_count, 2)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["direct_answer_protocol_recovery"]["status"], "failed")

    def test_mmlu_dominant_malformed_output_is_quarantined_from_capability_score(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {
                    "case_id": "mmlu_pro/%d" % index,
                    "task_id": "mmlu_pro/%d" % index,
                    "category": "other",
                    "prompt": "Question %d" % index,
                    "answer": "A",
                }
                for index in range(4)
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "mmlu_pro_reference_v1",
                        "dataset_revision": "fixture",
                        "sample_policy": "fixture",
                        "category_count": 1,
                    },
                    handle,
                )

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "primary_metric": {"name": "accuracy", "value": 0.25},
                "metrics": {
                    "accuracy": 0.25,
                    "correct_count": 1,
                    "total_count": 4,
                    "invalid_count": 3,
                },
                "case_results": [
                    {
                        "case_id": "mmlu_pro/%d" % index,
                        "task_id": "mmlu_pro/%d" % index,
                        "category": "other",
                        "expected": "A",
                        "predicted": "A" if index == 0 else None,
                        "correct": index == 0,
                    }
                    for index in range(4)
                ],
                "scoring_policy": "exact_multiple_choice_letter_accuracy_v4",
            }

        adapter = mock.Mock()
        adapter.generate_text.return_value = {
            "text": "<|channel>analysis<|channel> still reasoning",
            "status": "completed",
            "error": None,
            "output_tokens": 64,
        }
        request = RunRequest(
            model="google/gemma-4-12b",
            backend="llama.cpp",
            tier="gold",
            use_case="reasoning",
            output_dir=self.tempdir,
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                with mock.patch("infergrade.capabilities.container_image_identity", return_value={}):
                    execution = execute_capability_suite(adapter, request)

        result = execution.benchmark_results["mmlu_pro_reference_v1"]
        self.assertEqual(result["phase_timings"]["timing_version"], "benchmark_phase_timing_v1")
        self.assertGreaterEqual(result["phase_timings"]["total_wall_seconds"], 0.0)
        self.assertEqual(
            execution.task_performance["phase_timings"]["timing_version"],
            "capability_phase_timing_v1",
        )
        aggregate_timing = execution.task_performance["phase_timings"]
        self.assertEqual(aggregate_timing["total_wall_seconds"], result["phase_timings"]["total_wall_seconds"])
        self.assertLessEqual(
            sum(result["phase_timings"][key] for key in (
                "fixture_preparation_seconds", "generation_seconds", "scoring_seconds"
            )),
            result["phase_timings"]["total_wall_seconds"] + 0.001,
        )
        self.assertEqual(execution.status, "not_comparable")
        self.assertNotIn("mmlu_pro_reference_v1", execution.component_scores)
        self.assertIsNone(result["primary_metric"]["value"])
        self.assertEqual(result["output_shape_gate"]["status"], "blocked")
        self.assertEqual(result["output_shape_gate"]["strict_primary_metric"]["value"], 0.25)
        self.assertEqual(adapter.generate_text.call_count, 2)
        self.assertEqual(result["output_shape_gate"]["runtime_control_token_count"], 1)
        self.assertEqual(result["output_shape_gate"]["answer_budget_exhaustion_count"], 1)
        artifact_path = execution.artifacts["mmlu_pro_reference_v1"]["capability_run_path"]
        with open(artifact_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        self.assertEqual(artifact["summary"]["state"], "not_comparable")
        self.assertIsNone(artifact["summary"]["score"])
        self.assertEqual(artifact["summary"]["not_comparable_count"], 4)
        self.assertTrue(all(task["state"] == "not_comparable" for task in artifact["tasks"]))
        observations = capability_calibration.extract_calibration_observations(
            capability_calibration.load_json_documents([artifact_path])
        )
        self.assertEqual(len(observations), 1)
        self.assertEqual(observations[0]["admission_status"], "withheld")
        self.assertEqual(observations[0]["withheld_reason"], "bundle_summary_not_comparable")
        self.assertNotIn("score", observations[0])
        with open(execution.artifacts["_summary"]["capability_summary_path"], "r", encoding="utf-8") as handle:
            capability_summary = json.load(handle)
        reasoning = next(
            item for item in capability_summary["surfaces"] if item["surface"] == "local_reasoning_capability"
        )
        self.assertEqual(reasoning["state"], "not_comparable")
        public_summary = summarize_capability_execution(request, execution)
        self.assertEqual(public_summary["capability_state"], "not_comparable")
        self.assertIn("output_shape_gate_blocked", public_summary["capability_reason_codes"])

    def test_ifeval_dominant_empty_visible_responses_are_quarantined(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {
                    "case_id": "ifeval/%d" % index,
                    "prompt": "Follow instruction %d" % index,
                    "instruction_id_list": ["fixture"],
                }
                for index in range(4)
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "primary_metric": {"name": "prompt_strict_accuracy", "value": 0.25},
                "metrics": {
                    "prompt_strict_accuracy": 0.25,
                    "instruction_strict_accuracy": 0.25,
                    "prompt_loose_accuracy": 0.25,
                    "instruction_loose_accuracy": 0.25,
                },
            }

        adapter = mock.Mock()
        adapter.generate_text.side_effect = [
            {
                "text": "",
                "status": "completed",
                "output_tokens": 640,
            },
            {
                "text": "   ",
                "status": "completed",
                "output_tokens": 640,
            },
            {
                "text": "",
                "status": "completed",
                "output_tokens": 20,
            },
            {
                "text": "Visible answer",
                "status": "completed",
                "output_tokens": 3,
            },
        ]
        request = RunRequest(
            model="openbmb/MiniCPM5-1B",
            backend="llama.cpp",
            tier="canary",
            use_case="general_assistant",
            output_dir=self.tempdir,
            benchmark_check_ids=["ifeval"],
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                with mock.patch("infergrade.capabilities.container_image_identity", return_value={}):
                    execution = execute_capability_suite(adapter, request)

        result = execution.benchmark_results["ifeval"]
        self.assertEqual(execution.status, "not_comparable")
        self.assertNotIn("ifeval", execution.component_scores)
        self.assertIsNone(result["primary_metric"]["value"])
        self.assertEqual(result["generation_failure_count"], 3)
        self.assertEqual(result["model_output_failure_count"], 3)
        self.assertEqual(result["unscored_generation_failure_count"], 0)
        self.assertEqual(result["output_shape_gate"]["status"], "blocked")
        self.assertEqual(
            result["output_shape_gate"]["policy_id"],
            "visible_response_output_shape_gate_v1",
        )
        self.assertEqual(result["output_shape_gate"]["empty_visible_response_count"], 3)
        self.assertEqual(result["output_shape_gate"]["empty_visible_response_rate"], 0.75)
        self.assertEqual(result["output_shape_gate"]["answer_budget_exhaustion_count"], 2)
        self.assertIn(
            "dominant_empty_visible_response",
            result["output_shape_gate"]["reason_codes"],
        )
        with open(execution.artifacts["ifeval"]["predictions_path"], "r", encoding="utf-8") as handle:
            predictions = [json.loads(line) for line in handle if line.strip()]
        self.assertEqual(predictions[0]["generation_status"], "failed")
        self.assertEqual(predictions[0]["generation_failure_kind"], "model_output")
        self.assertEqual(predictions[0]["generation_error"], "Model produced no visible response.")

    def test_ifeval_isolated_empty_visible_response_remains_strictly_scored_wrong(self):
        from infergrade.capabilities import _visible_response_output_shape_gate

        spec = CAPABILITY_BENCHMARKS["ifeval"]
        predictions = [
            {"generation_status": "failed", "response": "", "output_tokens": 640},
            {"generation_status": "completed", "response": "Visible answer", "output_tokens": 3},
        ]
        summary = {
            "primary_metric": {"name": "prompt_strict_accuracy", "value": 0.5},
        }

        gate = _visible_response_output_shape_gate(spec, predictions, summary)

        self.assertEqual(gate["status"], "passed")
        self.assertEqual(gate["empty_visible_response_rate"], 0.5)
        self.assertEqual(gate["strict_primary_metric"]["value"], 0.5)

    def test_mmlu_isolated_malformed_output_remains_strictly_scored_wrong(self):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        predictions = [
            {"generation_status": "completed", "completion": "A"},
            {"generation_status": "completed", "completion": "explanation without a letter"},
        ]
        summary = {
            "primary_metric": {"name": "accuracy", "value": 0.5},
            "metrics": {"total_count": 2, "invalid_count": 1},
        }

        from infergrade.capabilities import _mmlu_output_shape_gate

        gate = _mmlu_output_shape_gate(spec, predictions, summary)

        self.assertEqual(gate["status"], "passed")
        self.assertEqual(gate["malformed_output_rate"], 0.5)
        self.assertEqual(gate["strict_primary_metric"]["value"], 0.5)

    def test_mmlu_large_response_distribution_collapse_is_quarantined(self):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        case_results = [
            {
                "expected": chr(ord("A") + (index % 10)),
                "predicted": "A" if index < 50 else "B",
            }
            for index in range(60)
        ]
        summary = {
            "primary_metric": {"name": "accuracy", "value": 0.1},
            "metrics": {"total_count": 60, "invalid_count": 0},
            "case_results": case_results,
        }

        from infergrade.capabilities import _multiple_choice_output_shape_gate

        gate = _multiple_choice_output_shape_gate(spec, [], summary)

        self.assertEqual(gate["status"], "blocked")
        self.assertEqual(gate["policy_id"], "multiple_choice_output_shape_gate_v2")
        self.assertIn("response_distribution_collapse", gate["reason_codes"])
        self.assertEqual(gate["valid_answer_count"], 60)
        self.assertEqual(gate["predicted_label_counts"], {"A": 50, "B": 10})
        self.assertEqual(gate["predicted_top_label_rate"], 0.833333)
        self.assertEqual(gate["expected_top_label_rate"], 0.1)

    def test_mmlu_small_response_distribution_canary_is_not_quarantined(self):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        case_results = [
            {
                "expected": chr(ord("A") + (index % 10)),
                "predicted": "A",
            }
            for index in range(40)
        ]
        summary = {
            "primary_metric": {"name": "accuracy", "value": 0.1},
            "metrics": {"total_count": 40, "invalid_count": 0},
            "case_results": case_results,
        }

        from infergrade.capabilities import _multiple_choice_output_shape_gate

        gate = _multiple_choice_output_shape_gate(spec, [], summary)

        self.assertEqual(gate["status"], "passed")
        self.assertNotIn("response_distribution_collapse", gate["reason_codes"])
        self.assertEqual(gate["valid_answer_count"], 40)

    def test_mmlu_concentrated_reference_distribution_is_not_quarantined(self):
        spec = CAPABILITY_BENCHMARKS["mmlu_pro_reference_v1"]
        case_results = [{"expected": "A", "predicted": "A"} for _index in range(60)]
        summary = {
            "primary_metric": {"name": "accuracy", "value": 1.0},
            "metrics": {"total_count": 60, "invalid_count": 0},
            "case_results": case_results,
        }

        from infergrade.capabilities import _multiple_choice_output_shape_gate

        gate = _multiple_choice_output_shape_gate(spec, [], summary)

        self.assertEqual(gate["status"], "passed")
        self.assertNotIn("response_distribution_collapse", gate["reason_codes"])
        self.assertEqual(gate["expected_label_counts"], {"A": 60})
        self.assertEqual(gate["expected_top_label_rate"], 1.0)

    def test_mmlu_pro_artifact_distinguishes_wrong_malformed_and_generation_failed_tasks(self):
        def fake_prepare(spec, benchmark_dir, tier):
            cases = [
                {
                    "case_id": "mmlu_pro/1",
                    "task_id": "mmlu_pro/1",
                    "category": "math",
                    "prompt": "Wrong answer case",
                    "answer": "D",
                },
                {
                    "case_id": "mmlu_pro/2",
                    "task_id": "mmlu_pro/2",
                    "category": "other",
                    "prompt": "Malformed answer case",
                    "answer": "B",
                },
                {
                    "case_id": "mmlu_pro/3",
                    "task_id": "mmlu_pro/3",
                    "category": "science",
                    "prompt": "Generation failure case",
                    "answer": "C",
                },
            ]
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for case in cases:
                    handle.write(json.dumps(case) + "\n")
            with open(os.path.join(benchmark_dir, "benchmark_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "benchmark_id": "mmlu_pro_reference_v1",
                        "dataset_revision": "54611cde22c74cca43dd78732198de6abe971398",
                        "sample_policy": "category_round_robin_v1",
                        "category_count": 3,
                    },
                    handle,
                )

        def fake_generate(request, prompt, max_tokens):
            if "Wrong answer" in prompt:
                return {"text": "A", "status": "completed", "error": None}
            if "Malformed answer" in prompt:
                return {"text": "I am not sure.", "status": "completed", "error": None}
            return {"text": "", "status": "failed", "error": "runtime stopped"}

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": "mmlu_pro_reference_v1",
                "display_name": "MMLU-Pro reference",
                "status": "partial",
                "primary_metric": {"name": "accuracy", "value": 0.0},
                "metrics": {"accuracy": 0.0, "correct_count": 0, "total_count": 2, "invalid_count": 1},
                "category_metrics": {
                    "math": {"accuracy": 0.0, "correct_count": 0, "total_count": 1},
                    "other": {"accuracy": 0.0, "correct_count": 0, "total_count": 1},
                },
                "case_results": [
                    {
                        "case_id": "mmlu_pro/1",
                        "task_id": "mmlu_pro/1",
                        "category": "math",
                        "expected": "D",
                        "predicted": "A",
                        "correct": False,
                    },
                    {
                        "case_id": "mmlu_pro/2",
                        "task_id": "mmlu_pro/2",
                        "category": "other",
                        "expected": "B",
                        "predicted": None,
                        "correct": False,
                    },
                ],
                "scoring_policy": "exact_multiple_choice_letter_accuracy_v1",
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=self.tempdir,
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            simulate=False,
        )
        adapter = mock.Mock()
        adapter.generate_text.side_effect = fake_generate
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(adapter, request)

        capability_run_path = execution.artifacts["mmlu_pro_reference_v1"]["capability_run_path"]
        with open(capability_run_path, "r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        tasks = {task["task_id"]: task for task in artifact["tasks"]}
        self.assertEqual(tasks["mmlu_pro/1"]["state"], "scored")
        self.assertEqual(tasks["mmlu_pro/1"]["score"], 0.0)
        self.assertIsNone(tasks["mmlu_pro/1"]["error_class"])
        self.assertEqual(tasks["mmlu_pro/2"]["state"], "scored")
        self.assertEqual(tasks["mmlu_pro/2"]["score"], 0.0)
        self.assertIsNone(tasks["mmlu_pro/2"]["error_class"])
        self.assertFalse(tasks["mmlu_pro/2"]["format_valid"])
        self.assertEqual(tasks["mmlu_pro/2"]["format_violation"], "malformed_output")
        self.assertEqual(tasks["mmlu_pro/3"]["state"], "failed")
        self.assertIsNone(tasks["mmlu_pro/3"]["score"])
        self.assertEqual(tasks["mmlu_pro/3"]["error_class"], "generation_failed")
        self.assertEqual(artifact["summary"]["state"], "partial")

    def test_execute_capability_suite_handles_partial_failures(self):
        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"case_id": "case-1", "task_id": "Task/1", "prompt": "Write code"}) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            if spec.benchmark_id == "evalplus_mbpp":
                raise RuntimeError("mbpp failed")
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "scoring_policy": "evalplus_pass_at_1_normalized_v2",
                "primary_metric": {"name": spec.primary_metric_name, "value": 0.5},
                "metrics": {spec.primary_metric_name: 0.5},
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="gold",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_FakeAdapter(), request)
        self.assertEqual(execution.status, "partial")
        self.assertIsNone(execution.score)
        self.assertEqual(execution.score_details["observed_weighted_score"], 0.5)
        self.assertIn("insufficient_scored_components", execution.score_details["failed_gates"])
        self.assertEqual(execution.benchmark_results["evalplus_mbpp"]["status"], "failed")
        failed_timing = execution.benchmark_results["evalplus_mbpp"]["phase_timings"]
        self.assertIsNotNone(failed_timing["fixture_preparation_seconds"])
        self.assertIsNotNone(failed_timing["generation_seconds"])
        self.assertIsNone(failed_timing["scoring_seconds"])
        self.assertGreaterEqual(failed_timing["total_wall_seconds"], failed_timing["generation_seconds"])

    def test_summarize_capability_execution_reports_state_and_coverage(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="agentic_coding",
            suite_id="coding_standard_v3",
            suite_ids=["coding_code_editing", "quant_fidelity"],
            benchmark_tier="standard",
            benchmark_group_ids=["coding_core", "coding_breadth", "deployment_chat", "deployment_long_context", "quant_fidelity"],
            benchmark_check_ids=["evalplus_humaneval", "evalplus_mbpp"],
            components=["EvalPlus HumanEval+", "EvalPlus MBPP+"],
            score=0.72,
            score_method="mean_primary_metric_v1",
            component_scores={"evalplus_humaneval": 0.72},
            confidence=0.6,
            status="partial",
            benchmark_results={
                "evalplus_humaneval": {
                    "benchmark_id": "evalplus_humaneval",
                    "display_name": "EvalPlus HumanEval+",
                    "status": "completed",
                    "primary_metric": {"name": "pass_at_1_plus", "value": 0.72},
                    "primary_metric_uncertainty": {
                        "policy_id": "binomial_score_uncertainty_v1",
                        "lower_bound": 0.62,
                        "upper_bound": 0.8,
                    },
                }
            },
        )
        summary = summarize_capability_execution(request, execution, completed_at="2026-04-02T12:00:00Z")
        self.assertEqual(summary["capability_state"], "partial")
        self.assertIn("partial_coverage", summary["capability_reason_codes"])
        self.assertEqual(summary["benchmark_coverage"]["planned_count"], 2)
        self.assertEqual(summary["benchmark_coverage"]["scored_count"], 1)
        self.assertEqual(len(summary["capability_component_reports"]), 2)
        completed_component = next(
            item for item in summary["capability_component_reports"] if item["benchmark_id"] == "evalplus_humaneval"
        )
        self.assertEqual(completed_component["surface"], "local_coding_capability")
        self.assertEqual(completed_component["evidence_lane_id"], "reference")
        self.assertEqual(completed_component["confidence_label"], "sampled_reference")
        self.assertEqual(
            completed_component["primary_metric_uncertainty"]["lower_bound"],
            0.62,
        )
        missing_component = next(
            item for item in summary["capability_component_reports"] if item["benchmark_id"] == "evalplus_mbpp"
        )
        self.assertIsNone(missing_component["confidence_label"])
        self.assertEqual(summary["capability_suite_ids"], ["coding_code_editing", "quant_fidelity"])
        self.assertIn("evalplus_humaneval", summary["selected_benchmark_check_ids"])
        self.assertEqual(summary["benchmark_protocol_identity"]["status"], "incomplete")
        self.assertEqual(
            summary["benchmark_protocol_identity"]["missing_benchmark_ids"],
            ["evalplus_humaneval"],
        )
        self.assertIsNone(summary["benchmark_protocol_identity"]["fingerprint_sha256"])

    def test_explicit_reasoning_checks_do_not_claim_suite_is_unavailable(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["reasoning_exact_answer_v1", "mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="reasoning",
            suite_id=None,
            suite_ids=[],
            benchmark_tier="canary",
            benchmark_group_ids=[],
            benchmark_check_ids=["reasoning_exact_answer_v1", "mmlu_pro_reference_v1"],
            components=["Reasoning exact answer", "MMLU-Pro reference"],
            score=0.68,
            score_method="weighted_primary_metric_v2",
            component_scores={"reasoning_exact_answer_v1": 1.0, "mmlu_pro_reference_v1": 0.6},
            confidence=0.5,
            status="completed",
            benchmark_results={
                benchmark_id: {
                    "benchmark_id": benchmark_id,
                    "status": "completed",
                    "primary_metric": {"name": "accuracy", "value": score},
                }
                for benchmark_id, score in (
                    ("reasoning_exact_answer_v1", 1.0),
                    ("mmlu_pro_reference_v1", 0.6),
                )
            },
        )
        summary = summarize_capability_execution(request, execution)
        self.assertNotIn("suite_unavailable_for_use_case", summary["capability_reason_codes"])
        self.assertIn("benchmark_suite_scored", summary["capability_reason_codes"])

    def test_completed_checks_without_a_headline_keep_the_score_gate(self):
        for use_case, check in (("reasoning", "reasoning_exact_answer_v1"), ("agentic_coding", "coding_static_repair_v1")):
            request = RunRequest(
                model="local/test", backend="llama.cpp", tier="canary", simulate=False,
                use_case=use_case, benchmark_check_ids=[check], output_dir=self.tempdir,
            )
            execution = CapabilityExecution(
                use_case=use_case, suite_id=None, suite_ids=[], benchmark_tier="canary",
                benchmark_group_ids=[], benchmark_check_ids=[check], components=[check],
                score=None, score_method=None, component_scores={}, confidence=None, status="unavailable",
            )
            pending = summarize_capability_execution(request, execution)
            self.assertEqual(pending["capability_reason_codes"], ["benchmark_not_yet_run"])
            for score in (0.0, 1.0):
                with self.subTest(check=check, score=score):
                    execution.status = "completed"
                    execution.component_scores = {check: score}
                    execution.benchmark_results = {check: {"status": "completed", "primary_metric": {"value": score}}}
                    execution.score_details = score_for_use_case(use_case, execution.component_scores, benchmark_tier="canary")
                    execution.score = execution.score_details["score"]
                    summary = summarize_capability_execution(request, execution)
                    self.assertEqual(summary["benchmark_coverage"]["coverage_state"], "complete")
                    self.assertEqual(summary["capability_state"], "partial")
                    self.assertIsNone(summary["capability_score"])
                    self.assertEqual(summary["capability_reason_codes"], ["insufficient_weighted_coverage"])

    def test_reasoning_component_report_preserves_compact_format_miss_diagnostic(self):
        request = RunRequest(
            model="Qwen/Qwen3.5-9B",
            backend="llama.cpp",
            tier="canary",
            use_case="reasoning",
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="reasoning",
            suite_id=None,
            suite_ids=[],
            benchmark_tier="canary",
            benchmark_group_ids=[],
            benchmark_check_ids=["mmlu_pro_reference_v1"],
            components=["MMLU-Pro reference"],
            score=None,
            score_method="weighted_primary_metric_v2",
            component_scores={"mmlu_pro_reference_v1": 0.6},
            confidence=0.5,
            status="completed",
            benchmark_results={
                "mmlu_pro_reference_v1": {
                    "benchmark_id": "mmlu_pro_reference_v1",
                    "status": "completed",
                    "primary_metric": {"name": "accuracy", "value": 0.6},
                    "metrics": {
                        "accuracy": 0.6,
                        "correct_count": 15,
                        "total_count": 25,
                        "invalid_count": 1,
                        "malformed_output_count": 1,
                    },
                }
            },
        )
        summary = summarize_capability_execution(request, execution)
        self.assertEqual(summary["capability_component_reports"][0]["malformed_output_count"], 1)

    def test_summarize_capability_execution_keeps_failed_state_distinct_from_missing(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="agentic_coding",
            suite_id="coding_standard_v3",
            suite_ids=["coding_code_editing"],
            benchmark_tier="standard",
            benchmark_group_ids=["coding_core", "coding_breadth"],
            benchmark_check_ids=["evalplus_humaneval", "evalplus_mbpp"],
            components=["EvalPlus HumanEval+", "EvalPlus MBPP+"],
            score=None,
            score_method=None,
            component_scores={},
            confidence=None,
            status="failed",
            benchmark_results={
                "evalplus_humaneval": {
                    "benchmark_id": "evalplus_humaneval",
                    "display_name": "EvalPlus HumanEval+",
                    "status": "failed",
                    "message": "container exited non-zero",
                }
            },
        )
        summary = summarize_capability_execution(request, execution, completed_at="2026-04-03T12:00:00Z")
        self.assertEqual(summary["capability_state"], "failed")
        self.assertEqual(summary["capability_status"], "failed")
        self.assertIn("benchmark_execution_failed", summary["capability_reason_codes"])
        self.assertEqual(summary["benchmark_coverage"]["coverage_state"], "missing")
        self.assertEqual(summary["benchmark_coverage"]["planned_count"], 2)
        self.assertEqual(summary["benchmark_coverage"]["scored_count"], 0)
        failed_component = next(
            item for item in summary["capability_component_reports"] if item["benchmark_id"] == "evalplus_humaneval"
        )
        self.assertEqual(failed_component["status"], "failed")
        self.assertIsNone(failed_component["confidence_label"])
        self.assertEqual(summary["capability_run_count"], 0)

    def test_host_mount_path_maps_listener_runs_dir_to_host_runs_dir(self):
        benchmark_dir = os.path.join("/app/runs", "run_example", "artifacts", "capability", "ifeval")
        with mock.patch.dict(
            "os.environ",
            {
                "INFERGRADE_HOST_RUNS_DIR": "/Users/tester/infergrade-runner/runs",
            },
            clear=False,
        ):
            self.assertEqual(
                _host_mount_path(benchmark_dir),
                "/Users/tester/infergrade-runner/runs/run_example/artifacts/capability/ifeval",
            )

    def test_run_capability_container_uses_host_runs_dir_for_nested_docker_mounts(self):
        benchmark_dir = os.path.join("/app/runs", "run_example", "artifacts", "capability", "evalplus_humaneval")
        with mock.patch.dict(
            "os.environ",
            {
                "INFERGRADE_HOST_RUNS_DIR": "/Users/tester/infergrade-runner/runs",
            },
            clear=False,
        ):
            with mock.patch("infergrade.capabilities.install_image"):
                with mock.patch("infergrade.capabilities.subprocess.run", return_value=mock.Mock(returncode=0, stdout="", stderr="")) as run_mock:
                    _run_capability_container("infergrade-evalplus:local", benchmark_dir, ["prepare", "--output-dir", "/work"])
        command = run_mock.call_args[0][0]
        self.assertIn(
            "/Users/tester/infergrade-runner/runs/run_example/artifacts/capability/evalplus_humaneval:/work",
            command,
        )
        self.assertIn("--network", command)
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--cap-drop", command)
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertEqual(
            command[command.index("--user") + 1],
            "%s:%s" % (getattr(os, "getuid", lambda: 0)(), getattr(os, "getgid", lambda: 0)()),
        )
        self.assertIn("no-new-privileges", command)
        self.assertIn("--read-only", command)
        self.assertIn("/tmp:rw,noexec,nosuid,nodev,size=512m", command)
        self.assertEqual(command[command.index("--pids-limit") + 1], "256")
        self.assertEqual(command[command.index("--memory") + 1], "4g")
        self.assertEqual(command[command.index("--memory-swap") + 1], "4g")
        policy = _capability_container_policy()
        self.assertEqual(policy["container_user"], "host_uid_gid")
        self.assertEqual(policy["container_user_id"], command[command.index("--user") + 1])

    def test_repository_edit_container_retains_only_privilege_drop_capabilities(self):
        command = _capability_container_command(
            "ghcr.io/bfogels/infergrade-repository-edit:0.3.58",
            "/tmp/repository-edit",
            ["evaluate", "--output-dir", "/work"],
        )
        added = [command[index + 1] for index, item in enumerate(command) if item == "--cap-add"]
        self.assertEqual(added, ["SETUID", "SETGID"])
        self.assertEqual(command[command.index("--cap-drop") + 1], "ALL")
        self.assertNotIn("--user", command)
        policy = _capability_container_policy("infergrade-repository-edit:local")
        self.assertEqual(policy["capabilities"], "setuid_setgid_only")
        self.assertEqual(policy["container_user"], "root_supervisor")
        self.assertEqual(policy["container_user_id"], "0:0")
        self.assertEqual(policy["generated_code_user"], "nobody:65534")
        self.assertIn("irreversibly drop", policy["capability_exception_reason"])

    def test_evaluate_benchmark_propagates_trusted_count_only_to_bound_scorers(self):
        repository_spec = CAPABILITY_BENCHMARKS["repository_edit_smoke_v1"]
        evalplus_spec = CAPABILITY_BENCHMARKS["evalplus_humaneval"]
        with mock.patch(
            "infergrade.capabilities._run_capability_container"
        ) as container_mock, mock.patch(
            "infergrade.capabilities.read_json", return_value={}
        ):
            _evaluate_benchmark(repository_spec, self.tempdir, 6)
            _evaluate_benchmark(evalplus_spec, self.tempdir, 6)

        self.assertEqual(
            container_mock.call_args_list[0],
            mock.call(
                repository_spec.container_image,
                self.tempdir,
                [
                    "evaluate",
                    "--output-dir",
                    "/work",
                    "--expected-count",
                    "6",
                ],
            ),
        )
        self.assertEqual(
            container_mock.call_args_list[1],
            mock.call(
                evalplus_spec.container_image,
                self.tempdir,
                [
                    "evaluate",
                    "--output-dir",
                    "/work",
                    "--dataset",
                    "humaneval",
                ],
            ),
        )
    def test_execute_capability_suite_reports_benchmark_progress(self):
        events = []

        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for index in range(10):
                    handle.write(
                        json.dumps({"case_id": "case-%d" % index, "task_id": "Task/%d" % index, "prompt": "Write code"}) + "\n"
                    )

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "primary_metric": {"name": spec.primary_metric_name, "value": 0.7},
                "metrics": {spec.primary_metric_name: 0.7},
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="agentic_coding",
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execute_capability_suite(_FakeAdapter(), request, progress_callback=events.append)
        event_types = [event["event"] for event in events]
        self.assertIn("benchmark_preparing", event_types)
        self.assertIn("benchmark_started", event_types)
        self.assertIn("case_progress", event_types)
        self.assertIn("benchmark_completed", event_types)
        preparing = next(event for event in events if event["event"] == "benchmark_preparing")
        self.assertIn("benchmark image and cases", preparing["message"])

    def test_execute_capability_suite_scores_supported_assistant_lane(self):
        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"case_id": "case-1", "task_id": "IFEval/1", "prompt": "Follow the instruction"}) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            score = 0.84 if spec.benchmark_id == "ifeval" else 0.9
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "primary_metric": {"name": spec.primary_metric_name, "value": score},
                "metrics": {spec.primary_metric_name: score},
            }

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_FakeAdapter(), request)
        self.assertEqual(execution.status, "completed")
        self.assertEqual(execution.component_scores["ifeval"], 0.84)
        self.assertEqual(execution.component_scores["multiturn_chat_memory_v1"], 0.9)
        self.assertIn("ifeval", execution.benchmark_results)
        self.assertIn("multiturn_chat_memory_v1", execution.benchmark_results)

    def test_execute_capability_suite_marks_all_generation_failures_as_failed(self):
        class _AlwaysFailingAdapter(object):
            def generate_text(self, request, prompt, max_tokens):
                raise RuntimeError("unknown model architecture: 'gemma4'")

        def fake_prepare(spec, benchmark_dir, tier):
            with open(os.path.join(benchmark_dir, "cases.jsonl"), "w", encoding="utf-8") as handle:
                for index in range(3):
                    handle.write(json.dumps({"case_id": "case-%d" % index, "task_id": "IFEval/%d" % index, "prompt": "Follow"}) + "\n")

        def fake_evaluate(spec, benchmark_dir, expected_count):
            return {
                "benchmark_id": spec.benchmark_id,
                "display_name": spec.display_name,
                "status": "completed",
                "primary_metric": {"name": spec.primary_metric_name, "value": 0.0},
                "metrics": {spec.primary_metric_name: 0.0},
            }

        request = RunRequest(
            model="google/gemma-4-27b-it",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=self.tempdir,
            simulate=False,
        )
        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            with mock.patch("infergrade.capabilities._evaluate_benchmark", side_effect=fake_evaluate):
                execution = execute_capability_suite(_AlwaysFailingAdapter(), request)
        self.assertEqual(execution.status, "failed")
        self.assertEqual(execution.score, None)
        self.assertEqual(execution.benchmark_results["ifeval"]["status"], "failed")
        self.assertEqual(execution.benchmark_results["ifeval"]["generation_failure_severity"], "all_failed")
        self.assertEqual(execution.benchmark_results["ifeval"]["generation_failure_count"], 3)

    def test_execute_capability_suite_writes_real_failure_summary_artifact(self):
        def fake_prepare(spec, benchmark_dir, tier):
            raise RuntimeError("prepare failed")

        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            benchmark_check_ids=["ifeval"],
            output_dir=self.tempdir,
            simulate=False,
        )

        with mock.patch("infergrade.capabilities._prepare_benchmark_cases", side_effect=fake_prepare):
            execution = execute_capability_suite(_FakeAdapter(), request)

        timing = execution.benchmark_results["ifeval"]["phase_timings"]
        self.assertIsNone(timing["fixture_preparation_seconds"])
        self.assertIsNone(timing["generation_seconds"])
        self.assertIsNone(timing["scoring_seconds"])
        self.assertGreaterEqual(timing["total_wall_seconds"], 0.0)
        summary_path = execution.artifacts["ifeval"]["summary_path"]
        self.assertTrue(os.path.exists(summary_path))
        capability_summary_path = execution.artifacts["_summary"]["capability_summary_path"]
        with open(capability_summary_path, "r", encoding="utf-8") as handle:
            capability_summary = json.load(handle)
        pointers = capability_summary["capability_artifacts"]
        self.assertEqual(pointers[0]["artifact_kind"], "benchmark_summary")
        self.assertEqual(pointers[0]["path"], "artifacts/capability/ifeval/summary.json")
        self.assertTrue(os.path.exists(os.path.join(self.tempdir, pointers[0]["path"])))

    def test_summarize_capability_execution_marks_dominant_generation_failures_as_degraded(self):
        request = RunRequest(
            model="Qwen/Qwen2.5-7B-Instruct",
            backend="llama.cpp",
            tier="standard",
            use_case="general_assistant",
            output_dir=self.tempdir,
            simulate=False,
        )
        execution = CapabilityExecution(
            use_case="general_assistant",
            suite_id="assistant_standard_v2",
            suite_ids=["chat_instruction_following"],
            benchmark_tier="standard",
            benchmark_group_ids=["instruction_following"],
            benchmark_check_ids=["ifeval"],
            components=["IFEval"],
            score=None,
            score_method="mean_primary_metric_v1",
            component_scores={},
            confidence=0.6,
            status="partial",
            benchmark_results={
                "ifeval": {
                    "benchmark_id": "ifeval",
                    "display_name": "IFEval",
                    "status": "degraded",
                    "primary_metric": {"name": "prompt_strict_accuracy", "value": 0.41},
                    "generation_failure_count": 60,
                    "generation_failure_rate": 0.6,
                    "generation_failure_severity": "dominant",
                    "completed_cases": 40,
                    "total_cases": 100,
                }
            },
        )
        summary = summarize_capability_execution(request, execution, completed_at="2026-04-03T12:00:00Z")
        self.assertEqual(summary["capability_state"], "partial")
        self.assertIn("generation_failures_dominant", summary["capability_reason_codes"])
        self.assertEqual(summary["benchmark_coverage"]["scored_count"], 0)
        self.assertEqual(summary["capability_component_reports"][0]["generation_failure_severity"], "dominant")


if __name__ == "__main__":
    unittest.main()
