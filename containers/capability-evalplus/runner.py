import argparse
import hashlib
import importlib
import json
import os
import tempfile
from collections import Counter

from evalplus.data import get_human_eval_plus, get_mbpp_plus, write_jsonl
from evalplus.data.mbpp import mbpp_serialize_inputs
from evalplus.evaluate import evaluate as evalplus_evaluate

EVALPLUS_REVISION = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
EVALPLUS_STATUSES = ("pass", "fail", "timeout")
SCORING_POLICY = "evalplus_pass_at_1_plus_conjunction_v3"


def _write_json(path: str, payload) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _read_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _configure_dataset_override(dataset: str, override_path: str) -> None:
    """Point EvalPlus at InferGrade's pinned subset before evaluation.

    EvalPlus reads its override environment variables into module-level constants
    at import time. This runner imports EvalPlus helpers at process start, so
    setting only os.environ here would leave the evaluator using the full upstream
    dataset and make valid subset runs fail with ``Missing problems in samples``.
    Updating both the environment and the owning module keeps the public evaluator
    API while making the selected fixture explicit and deterministic.
    """
    if dataset == "humaneval":
        variable = "HUMANEVAL_OVERRIDE_PATH"
        module_name = "evalplus.data.humaneval"
    elif dataset == "mbpp":
        variable = "MBPP_OVERRIDE_PATH"
        module_name = "evalplus.data.mbpp"
    else:
        raise ValueError("Unsupported EvalPlus dataset: %s" % dataset)
    os.environ[variable] = override_path
    setattr(importlib.import_module(module_name), variable, override_path)


def _validate_prediction_coverage(predictions, expected_tasks) -> None:
    expected_ids = [str(task["task_id"]) for task in expected_tasks]
    prediction_ids = [str(row.get("task_id") or "") for row in predictions]
    duplicate_ids = sorted(task_id for task_id, count in Counter(prediction_ids).items() if count > 1)
    missing_ids = sorted(set(expected_ids) - set(prediction_ids))
    unexpected_ids = sorted(set(prediction_ids) - set(expected_ids))
    if duplicate_ids or missing_ids or unexpected_ids:
        details = []
        if missing_ids:
            details.append("missing=%s" % ",".join(missing_ids[:10]))
        if unexpected_ids:
            details.append("unexpected=%s" % ",".join(unexpected_ids[:10]))
        if duplicate_ids:
            details.append("duplicates=%s" % ",".join(duplicate_ids[:10]))
        raise ValueError("EvalPlus prediction coverage does not match the pinned subset: %s" % "; ".join(details))


def _dataset_problems(dataset: str):
    if dataset == "humaneval":
        return get_human_eval_plus()
    if dataset == "mbpp":
        return get_mbpp_plus()
    raise ValueError("Unsupported EvalPlus dataset: %s" % dataset)


def _jsonl_ready_task(dataset: str, task: dict) -> dict:
    normalized = dict(task)
    if dataset == "mbpp":
        normalized["base_input"] = mbpp_serialize_inputs(task["task_id"], task["base_input"])
        normalized["plus_input"] = mbpp_serialize_inputs(task["task_id"], task["plus_input"])
    json.dumps(normalized)
    return normalized


def _sample_items(dataset: str, items, limit: int = None):
    """Avoid positional dataset bias with a pinned, order-independent rank."""
    ranked = sorted(
        items,
        key=lambda item: hashlib.sha256(
            (
                "evalplus_sha256_rank_v1\0"
                + EVALPLUS_REVISION
                + "\0"
                + dataset
                + "\0"
                + str(item[0])
            ).encode("utf-8")
        ).hexdigest(),
    )
    if not limit or limit >= len(ranked):
        return ranked
    return ranked[:limit]


def _selection_digest(task_ids) -> str:
    return hashlib.sha256("\n".join(sorted(task_ids)).encode("utf-8")).hexdigest()


def _sample_policy(dataset: str, case_count: int) -> str:
    return "%s_sha256_rank_%d_from_evalplus_revision_v1" % (
        dataset,
        case_count,
    )


def _pass_at_1(results: dict, suite: str) -> float:
    suites = results.get("pass_at_k")
    if not isinstance(suites, dict) or not isinstance(suites.get(suite), dict):
        raise ValueError("EvalPlus pass_at_k.%s is missing or malformed" % suite)
    value = suites[suite].get("pass@1")
    # Range comparison also rejects NaN, infinities and integers too large for a float.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("EvalPlus pass_at_k.%s.pass@1 is missing or invalid" % suite)
    return float(value)


def _case_result_for_task(task_id: str, payload) -> dict:
    """Score one sample: a task passes only when both base and extra (plus) tests pass, as upstream does."""
    if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
        raise ValueError("EvalPlus result for %s must be exactly one result row" % task_id)
    row = payload[0]
    if row.get("task_id") != task_id:
        raise ValueError("EvalPlus result row for %s has an absent or mismatched task_id" % task_id)
    base_status = row.get("base_status")
    plus_status = row.get("plus_status")
    if base_status not in EVALPLUS_STATUSES or plus_status not in EVALPLUS_STATUSES:
        raise ValueError("EvalPlus result row for %s has a missing or invalid base/plus status" % task_id)
    passed = base_status == "pass" and plus_status == "pass"
    if passed:
        failure_class = None
    elif "timeout" in (base_status, plus_status):
        failure_class = "timeout"
    else:
        failure_class = "test_failed"
    return {
        "task_id": task_id,
        "base_status": base_status,
        "plus_status": plus_status,
        "base_passed": base_status == "pass",
        "plus_passed": plus_status == "pass",
        "passed": passed,
        "failure_class": failure_class,
    }


def _validated_case_results(results, expected_task_ids) -> list:
    """Refuse incomplete, duplicated or inconsistent EvalPlus output before a summary is written."""
    if not isinstance(results, dict) or not isinstance(results.get("eval"), dict):
        raise ValueError("EvalPlus results must contain an eval mapping")
    expected = set(expected_task_ids)
    if not expected or len(expected) != len(expected_task_ids):
        raise ValueError("EvalPlus expected task ids must be non-empty and unique")
    evaluated = results["eval"]
    missing = sorted(expected - set(evaluated))
    unexpected_count = len(set(evaluated) - expected)
    if missing or unexpected_count:
        raise ValueError(
            "EvalPlus results do not match the pinned subset: missing=%s; unexpected_count=%d"
            % (",".join(missing[:10]), unexpected_count)
        )
    case_results = [_case_result_for_task(task_id, evaluated[task_id]) for task_id in sorted(expected)]
    for suite, field in (("base", "base_passed"), ("plus", "passed")):
        observed = sum(1 for item in case_results if item[field]) / float(len(case_results))
        if abs(_pass_at_1(results, suite) - observed) > 1e-9:
            raise ValueError("EvalPlus pass_at_k.%s.pass@1 disagrees with per-task outcomes" % suite)
    return case_results

def prepare(dataset: str, output_dir: str, limit: int = None) -> None:
    problems = _dataset_problems(dataset)
    items = _sample_items(dataset, list(problems.items()), limit)
    selected_tasks = [_jsonl_ready_task(dataset, problem) for _task_id, problem in items]
    selected_task_ids = [str(task["task_id"]) for task in selected_tasks]
    override_path = os.path.join(output_dir, "%s_override.jsonl" % dataset)
    write_jsonl(override_path, selected_tasks, drop_builtin=False)
    write_jsonl(
        os.path.join(output_dir, "cases.jsonl"),
        [
            {
                "case_id": task["task_id"],
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "entry_point": task["entry_point"],
                "dataset": dataset,
            }
            for task in selected_tasks
        ],
        drop_builtin=False,
    )
    _write_json(
        os.path.join(output_dir, "benchmark_metadata.json"),
        {
            "benchmark_id": "evalplus_%s" % dataset,
            "display_name": "EvalPlus %s" % dataset,
            "dataset": dataset,
            "case_count": len(selected_tasks),
            "evalplus_revision": EVALPLUS_REVISION,
            "sample_policy": _sample_policy(dataset, len(selected_tasks)),
            "selection_digest_algorithm": "sorted_utf8_newline_sha256_v1",
            "selection_sha256": _selection_digest(selected_task_ids),
            "override_path": override_path,
        },
    )


def evaluate(dataset: str, output_dir: str) -> None:
    override_path = os.path.join(output_dir, "%s_override.jsonl" % dataset)
    predictions_path = os.path.join(output_dir, "predictions.jsonl")
    samples_path = os.path.join(output_dir, "samples.jsonl")
    results_path = os.path.join(output_dir, "eval_results.json")
    summary_path = os.path.join(output_dir, "summary.json")

    predictions = _read_jsonl(predictions_path)
    expected_tasks = _read_jsonl(override_path)
    _validate_prediction_coverage(predictions, expected_tasks)
    write_jsonl(
        samples_path,
        [
            {
                "task_id": row["task_id"],
                "completion": row.get("completion", ""),
            }
            for row in predictions
        ],
        drop_builtin=False,
    )

    _configure_dataset_override(dataset, override_path)

    # The pinned evaluator prompts before overwriting an existing output.
    # A retry must validate its own fresh file before replacing prior results.
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        candidate = os.path.join(staging, "eval_results.json")
        evalplus_evaluate(
            dataset=dataset,
            samples=samples_path,
            output_file=candidate,
            parallel=max(1, os.cpu_count() or 1),
            i_just_wanna_run=True,
        )
        with open(candidate, "r", encoding="utf-8") as handle:
            results = json.load(handle)
        case_results = _validated_case_results(results, [str(task["task_id"]) for task in expected_tasks])
        os.replace(candidate, results_path)
    task_ids = [item["task_id"] for item in case_results]
    summary = {
        "benchmark_id": "evalplus_%s" % dataset,
        "display_name": "EvalPlus %s" % dataset,
        "status": "completed",
        "dataset": dataset,
        "case_count": len(task_ids),
        "evalplus_revision": EVALPLUS_REVISION,
        "sample_policy": _sample_policy(dataset, len(task_ids)),
        "selection_digest_algorithm": "sorted_utf8_newline_sha256_v1",
        "selection_sha256": _selection_digest(task_ids),
        "scoring_policy": SCORING_POLICY,
        "primary_metric": {
            "name": "pass_at_1_plus",
            "value": round(_pass_at_1(results, "plus"), 6),
        },
        "metrics": {
            "pass_at_1_base": round(_pass_at_1(results, "base"), 6),
            "pass_at_1_plus": round(_pass_at_1(results, "plus"), 6),
            "passed_count": len([item for item in case_results if item.get("passed")]),
            "failed_count": len([item for item in case_results if not item.get("passed")]),
            "total_count": len(case_results),
        },
        "case_results": case_results,
        "artifacts": {
            "results_path": results_path,
            "samples_path": samples_path,
            "override_path": override_path,
        },
    }
    _write_json(summary_path, summary)


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--dataset", required=True, choices=("humaneval", "mbpp"))
    prepare_parser.add_argument("--output-dir", required=True)
    prepare_parser.add_argument("--limit", type=int)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--dataset", required=True, choices=("humaneval", "mbpp"))
    evaluate_parser.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    if args.command == "prepare":
        prepare(args.dataset, args.output_dir, limit=args.limit)
        return 0
    evaluate(args.dataset, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
