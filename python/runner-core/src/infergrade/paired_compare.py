"""Experimental, offline: count how two saved runs did on the same benchmark items.

Reads the ``capability_run`` records two finished runs already saved and, for every benchmark both runs
hold with pass/fail item outcomes, pairs the items by id and counts them: scored in both runs, passed in
both, failed in both, passed in the first run only, passed in the second run only. The counts come from
``infergrade.paired_analysis.describe_paired``. Nothing is re-scored: an item passed when its saved task
record is ``scored`` with score 1 and failed when it is ``scored`` with score 0. Any other task state
(generation failed, quarantined, skipped) is missing evidence and is left out of the pairs, never counted
as a fail.

A benchmark is refused, with a reason, unless both runs carry the same benchmark id, the same protocol
block (fixture revision, item selection, dataset and sampling identity), the same generation settings, the
same scorer and the same items. Records the calibration reader would not admit are refused as well.

The default output is counts only. It runs no test, gives no interval and no label, and never says that
one run matches or beats the other. The research estimates and labels of ``compare_paired`` are
deliberately not exposed here. It never loads a model, reads prompts or answers, or contacts a service.

    python -m infergrade.paired_compare RUN_A RUN_B [--benchmark ID ...] [--json]

Exit status: 0 result printed (including refused benchmarks), 2 invalid or unreadable input.
See docs/paired_compare.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from infergrade import paired_analysis
from infergrade.benchmark_catalog import benchmark_evidence_exclusion_reason
# The calibration reader's own admission checks, reused unchanged so both readers accept the same records.
from infergrade.capability_calibration import (_bundle_summary_errors, _evalplus_artifact_errors,
                                               _withheld_sibling_reason, load_json_documents)
from infergrade.capability_contract import validate_current_capability_run_artifact
from infergrade.quant_identity import quantization_identity

FORMAT = "infergrade.experimental.paired_compare.v0"
STATEMENT = ("Counts of the same benchmark items as scored in two saved runs (A = first run, B = second run). "
             "They describe these two runs only. No statistical test was run.")
# Reasons this reader adds for what paired_analysis.check_compatible cannot see (it only sees two arms).
READER_REASONS = (
    "only_in_run_a",
    "only_in_run_b",
    "not_found",
    "ambiguous_benchmark",
    "benchmark_excluded",
    "artifact_not_admissible",
    "missing_identity",
    "non_binary_item_scores",
    "no_scored_items",
)
REFUSAL_REASONS = READER_REASONS + paired_analysis.REFUSAL_REASONS
RELATIONS = ("same_model_different_quant", "same_model_same_file", "same_model_quant_unconfirmed", "cross_model",
             "model_unrecorded")
RELATION_TEXT = {
    "same_model_different_quant": "same model reference, different quantization labels",
    "same_model_same_file": "same model reference and the same file hash",
    "same_model_quant_unconfirmed": "same model reference; quantization labels not distinguishable",
    "cross_model": "CROSS-MODEL: the runs record different models",
    "model_unrecorded": "model identity not recorded in at least one run",
}
SAME_MODEL_NOTE = ("The model reference is what each run was given, not verified: describe any difference as "
                   "between these two files.")
CROSS_MODEL_NOTE = "This is not a comparison of two quantizations of one model."
_PUBLIC_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}$")
_SCORER_KEYS = ("scorer_type", "scoring_policy")


class InputError(ValueError):
    """A run directory cannot be read at all. The message never quotes file contents."""


def _public_id(value: Any) -> Optional[str]:
    """The value when it is a short identifier that is safe to print, else None."""
    return value if isinstance(value, str) and _PUBLIC_ID.match(value) else None


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _mapping(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def load_run(path: str) -> Dict[str, Any]:
    """Read every ``capability_run`` record under one run directory, grouped by benchmark id.

    ``path`` is a run bundle directory or a single capability artifact directory. Records without a
    printable ``protocol.task_version`` are counted as unidentified; their benchmark is never guessed.
    """
    if not os.path.isdir(path):
        raise InputError("a run must be a directory holding saved capability run records")
    records = [doc for doc in load_json_documents([path]) if doc.get("artifact_kind") == "capability_run"]
    if not records:
        raise InputError("no capability run records were found in a run directory")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    unidentified = 0
    for record in records:
        benchmark_id = _public_id(_mapping(record.get("protocol")).get("task_version"))
        if benchmark_id is None:
            unidentified += 1
        else:
            by_id.setdefault(benchmark_id, []).append(record)
    return {"benchmarks": by_id, "capability_runs": len(records), "unidentified_records": unidentified}


def admission_errors(record: Dict[str, Any]) -> List[str]:
    """Why the calibration reader would not admit this record as evidence; empty when it would.

    A record beside an explicitly failed, partial or degraded bundle summary is kept: its unscored items
    stay missing evidence and the counts are marked partial.
    """
    errors = validate_current_capability_run_artifact(record) or _evalplus_artifact_errors(record)
    if not errors and not _withheld_sibling_reason(record):
        errors = _bundle_summary_errors(record)
    return list(errors)


def protocol_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    """Everything that must match besides the scorer: the protocol block and the generation settings."""
    protocol = _mapping(record.get("protocol"))
    subject = _mapping(record.get("subject"))
    identity = {"protocol.%s" % key: value for key, value in protocol.items() if key not in _SCORER_KEYS}
    identity["subject.generation_preset"] = subject.get("generation_preset")
    identity["subject.generation_policy"] = subject.get("generation_policy")
    return identity


def scorer_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    """The run-level scorer plus every scoring policy a scored item was actually graded with."""
    protocol = _mapping(record.get("protocol"))
    tasks = [task for task in record.get("tasks") or [] if isinstance(task, dict) and task.get("state") == "scored"]
    return {
        "scorer_type": protocol.get("scorer_type"),
        "scoring_policy": protocol.get("scoring_policy"),
        "item_scorers": sorted({"%s/%s" % (task.get("scorer_type"), task.get("scoring_policy")) for task in tasks}),
    }


def _missing_identity(record: Dict[str, Any]) -> bool:
    protocol = _mapping(record.get("protocol"))
    preset = _mapping(_mapping(record.get("subject")).get("generation_preset"))
    fixture = protocol.get("fixture_revision")
    return not (
        _public_id(record.get("capability_run_id"))
        and isinstance(fixture, str) and fixture.strip() and fixture.strip().lower() != "unknown"
        and isinstance(protocol.get("scoring_policy"), str) and protocol["scoring_policy"].strip()
        and isinstance(preset.get("generation_preset_id"), str) and preset["generation_preset_id"].strip()
    )


def item_observations(record: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Per-item pass/fail observations in the shape ``paired_analysis.build_arm`` takes.

    A ``scored`` task with score 1 passed and with score 0 failed. Any other state is ``missing``. Returns
    None when a scored task has any other score, because the benchmark is then not pass/fail per item.
    The placeholder option only says pass or fail; no answer is read.
    """
    observations = []
    for task in record.get("tasks") or []:
        task = _mapping(task)
        row = {"item_id": task.get("task_id"), "status": "missing", "selected_option": None, "correct": None}
        if task.get("state") == "scored":
            score = task.get("score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or score not in (0, 1):
                return None
            row.update(status="scored", selected_option="pass" if score == 1 else "fail", correct=score == 1)
        observations.append(row)
    return observations


def model_relation(record_a: Dict[str, Any], record_b: Dict[str, Any]) -> Dict[str, Any]:
    """Whether the two records name the same model, and the canonical quantization label of each file.

    Only ``subject.model`` is used. The model reference is compared without regard to case; nothing is
    inferred from a path. Quantization labels are the canonical ``quant_v1`` scheme or null.
    """
    sides = []
    for record in (record_a, record_b):
        model = _mapping(_mapping(record.get("subject")).get("model"))
        reference = model.get("model")
        label = model.get("quant_artifact_filename") or os.path.basename(str(model.get("quant_artifact") or ""))
        quant = quantization_identity(model.get("quantization_scheme"), label, None)
        scheme = quant["quantization_scheme"] if quant["canonicalization_status"] not in ("unknown", "conflict") else None
        sides.append({
            "model": reference.strip().casefold() if isinstance(reference, str) and reference.strip() else None,
            "quant": _public_id(scheme),
            "sha256": model.get("quant_artifact_sha256") if isinstance(model.get("quant_artifact_sha256"), str) else None,
        })
    a, b = sides
    if a["model"] is None or b["model"] is None:
        relation = "model_unrecorded"
    elif a["model"] != b["model"]:
        relation = "cross_model"
    elif a["sha256"] and a["sha256"] == b["sha256"]:
        relation = "same_model_same_file"
    elif a["quant"] and b["quant"] and a["quant"] != b["quant"]:
        relation = "same_model_different_quant"
    else:
        relation = "same_model_quant_unconfirmed"
    return {"relation": relation, "quantization": {"a": a["quant"], "b": b["quant"]}}


def _refusal(benchmark_id: str, reason: str, **extra: Any) -> Dict[str, Any]:
    if reason not in REFUSAL_REASONS:
        raise ValueError("unregistered refusal reason %r" % reason)
    return {"benchmark_id": benchmark_id, "status": "refused", "reason": reason, **extra}


def _counts(described: Dict[str, Any]) -> Dict[str, Any]:
    changes = described["correctness_changes"]
    absolute = described["absolute"]
    return {
        "items_in_panel": described["panel"]["items"],
        "items_compared": changes["items_compared"],
        "items_not_compared": described["panel"]["items"] - changes["items_compared"],
        "unscored_in_a": absolute["reference"]["missing"],
        "unscored_in_b": absolute["candidate"]["missing"],
        "both_passed": changes["both_correct"],
        "both_failed": changes["both_wrong"],
        "passed_in_a_only": changes["losses"],
        "passed_in_b_only": changes["gains"],
        "a_passed_of_compared": changes["both_correct"] + changes["losses"],
        "b_passed_of_compared": changes["both_correct"] + changes["gains"],
        "partial": changes["partial"],
    }


def _arms(benchmark_id: str, record_a: Dict[str, Any], record_b: Dict[str, Any]) -> Tuple[Any, Any]:
    """Two arms for one benchmark, or a refusal dictionary in place of the pair."""
    for side, record in (("a", record_a), ("b", record_b)):
        errors = admission_errors(record)
        if errors:
            return _refusal(benchmark_id, "artifact_not_admissible", run=side, error_count=len(errors)), None
        if _missing_identity(record):
            return _refusal(benchmark_id, "missing_identity", run=side), None
    arms = []
    for side, record in (("a", record_a), ("b", record_b)):
        observations = item_observations(record)
        if observations is None:
            return _refusal(benchmark_id, "non_binary_item_scores", run=side), None
        if not any(row["status"] == "scored" for row in observations):
            return _refusal(benchmark_id, "no_scored_items", run=side), None
        arms.append(paired_analysis.build_arm(
            observations,
            protocol_fingerprint=_fingerprint(protocol_identity(record)),
            scorer_version=_fingerprint(scorer_identity(record)),
            run_id=record.get("capability_run_id"),
        ))
    return arms[0], arms[1]


def compare_benchmark(benchmark_id: str, record_a: Dict[str, Any], record_b: Dict[str, Any]) -> Dict[str, Any]:
    """Paired counts for one benchmark held by both runs, or a refusal with a stable ``reason``."""
    if benchmark_evidence_exclusion_reason(benchmark_id):
        return _refusal(benchmark_id, "benchmark_excluded")
    relation = model_relation(record_a, record_b)
    lineage = "claimed" if relation["relation"].startswith("same_model") else "unknown"
    try:
        arm_a, arm_b = _arms(benchmark_id, record_a, record_b)
        if arm_b is None:
            return arm_a
        described = paired_analysis.describe_paired(arm_a, arm_b, lineage=lineage)
    except paired_analysis.PairedInputError as exc:
        extra = {}
        if exc.reason == "protocol_mismatch":
            left, right = protocol_identity(record_a), protocol_identity(record_b)
            differing = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
            extra["differs"] = sorted({key if _PUBLIC_ID.match(key) else "other" for key in differing})
        return _refusal(benchmark_id, exc.reason, **extra)
    # The placeholder option is pass/fail, so answer churn would only repeat the correctness counts.
    described.pop("answer_churn")
    protocol = _mapping(record_a.get("protocol"))
    return {
        "benchmark_id": benchmark_id,
        "status": "compared",
        **relation,
        "identity": {
            "fixture_revision": _public_id(protocol.get("fixture_revision")),
            "scoring_policy": _public_id(protocol.get("scoring_policy")),
            "generation_preset_id": _public_id(
                _mapping(_mapping(record_a.get("subject")).get("generation_preset")).get("generation_preset_id")),
        },
        "counts": _counts(described),
        "paired_counts": described,
    }


def compare_runs(run_a: str, run_b: str, *, benchmarks: Optional[List[str]] = None) -> Dict[str, Any]:
    """Compare two saved run directories item by item on every benchmark they share.

    Returns the ``infergrade.experimental.paired_compare.v0`` result. Raises :class:`InputError` when a
    directory cannot be read or holds no capability run record. A benchmark that cannot be paired is
    listed with ``status: refused`` and a ``reason``; it never raises.
    """
    side_a, side_b = load_run(run_a), load_run(run_b)
    held_a, held_b = side_a["benchmarks"], side_b["benchmarks"]
    wanted = sorted(set(benchmarks)) if benchmarks else sorted(set(held_a) | set(held_b))
    results = {}
    for benchmark_id in wanted:
        if _public_id(benchmark_id) is None:
            raise InputError("a --benchmark value is not a benchmark id")
        if benchmark_id not in held_a and benchmark_id not in held_b:
            results[benchmark_id] = _refusal(benchmark_id, "not_found")
        elif benchmark_id not in held_b:
            results[benchmark_id] = _refusal(benchmark_id, "only_in_run_a")
        elif benchmark_id not in held_a:
            results[benchmark_id] = _refusal(benchmark_id, "only_in_run_b")
        elif len(held_a[benchmark_id]) > 1 or len(held_b[benchmark_id]) > 1:
            # Repeats are separate runs; they are never pooled or picked between.
            results[benchmark_id] = _refusal(benchmark_id, "ambiguous_benchmark")
        else:
            results[benchmark_id] = compare_benchmark(benchmark_id, held_a[benchmark_id][0], held_b[benchmark_id][0])
    return {
        "format": FORMAT,
        "experimental": True,
        "statement": STATEMENT,
        "runs": {side: {key: loaded[key] for key in ("capability_runs", "unidentified_records")}
                 for side, loaded in (("a", side_a), ("b", side_b))},
        "benchmarks": [results[benchmark_id] for benchmark_id in wanted],
    }


def _relation_line(item: Dict[str, Any]) -> str:
    text = RELATION_TEXT[item["relation"]]
    quants = item["quantization"]
    if item["relation"] == "same_model_different_quant":
        text += " (A %s, B %s)" % (quants["a"], quants["b"])
    if item["relation"] == "cross_model":
        note = CROSS_MODEL_NOTE
    elif item["relation"].startswith("same_model"):
        note = SAME_MODEL_NOTE
    else:
        note = "Treat the runs as two unrelated files."
    return "%s. %s" % (text, note)


def render(result: Dict[str, Any]) -> str:
    """Plain-text counts for a :func:`compare_runs` result."""
    lines = ["Paired item counts (experimental, offline)", result["statement"]]
    compared = [item for item in result["benchmarks"] if item["status"] == "compared"]
    refused = [item for item in result["benchmarks"] if item["status"] == "refused"]
    for item in compared:
        counts = item["counts"]
        lines += ["", item["benchmark_id"], "  " + _relation_line(item)]
        rows = [
            ("items in the panel", counts["items_in_panel"]),
            ("scored in both runs", counts["items_compared"]),
            ("passed in both", counts["both_passed"]),
            ("failed in both", counts["both_failed"]),
            ("passed in A only", counts["passed_in_a_only"]),
            ("passed in B only", counts["passed_in_b_only"]),
            ("A passed, of those scored in both", counts["a_passed_of_compared"]),
            ("B passed, of those scored in both", counts["b_passed_of_compared"]),
        ]
        lines += ["  %-34s %d" % row for row in rows]
        if counts["partial"]:
            lines.append("  Partial: %d items were not scored in both runs (unscored in A: %d, in B: %d). They are "
                         "missing evidence, not fails, and the counts above are not a result for the whole panel."
                         % (counts["items_not_compared"], counts["unscored_in_a"], counts["unscored_in_b"]))
    if not compared:
        lines += ["", "No benchmark could be paired."]
    if refused:
        lines += ["", "Not paired:"]
        for item in refused:
            detail = " (differs: %s)" % ", ".join(item["differs"]) if item.get("differs") else ""
            detail += " (run %s)" % item["run"].upper() if item.get("run") else ""
            lines.append("  %s: %s%s" % (item["benchmark_id"], item["reason"], detail))
    for side in ("a", "b"):
        skipped = result["runs"][side]["unidentified_records"]
        if skipped:
            lines.append("Run %s holds %d capability run record(s) that name no benchmark; they were not read."
                         % (side.upper(), skipped))
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """Command-line entry point; returns the process exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.paired_compare",
        description="[experimental] Count how two saved runs did on the same benchmark items. Offline; reads "
                    "saved capability run records only. Prints counts, not a statistical comparison.")
    parser.add_argument("run_a", help="first saved run directory (A)")
    parser.add_argument("run_b", help="second saved run directory (B)")
    parser.add_argument("--benchmark", action="append", metavar="ID", help="only this benchmark id (repeatable)")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)
    try:
        result = compare_runs(args.run_a, args.run_b, benchmarks=args.benchmark)
    except InputError as exc:
        print("Cannot compare: %s. Nothing was compared." % exc, file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
