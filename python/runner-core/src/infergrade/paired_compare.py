"""Experimental, offline: count how two saved runs did on the same benchmark items.

Reads the ``capability_run`` records two finished runs already saved and, for every benchmark both runs
hold with pass/fail item outcomes, pairs the items by id and counts them: scored in both runs, passed in
both, failed in both, passed in the first run only, passed in the second run only. The counts come from
``infergrade.paired_analysis.describe_paired``. Nothing is re-scored: an item passed when its saved task
record is ``scored`` with score 1 and failed when it is ``scored`` with score 0. Any other task state
(generation failed, quarantined, skipped) is missing evidence and is left out of the pairs, never counted
as a fail.

A benchmark is refused, with a reason, unless both runs scored it as a whole (``summary.state`` is
``scored`` and, in a bundle, the sibling summary does not mark it failed, partial, degraded or not
comparable), and both carry the same benchmark id, the same protocol block (fixture revision, item
selection, dataset and sampling identity), the same recorded generation preset and output token budgets,
the same scorer and the same items. Records that fail the calibration reader's schema, EvalPlus or
sibling-summary checks are refused as well.

The default output is counts only. It runs no test, gives no interval and no label, and never says that
one run matches or beats the other. The research estimates and labels of ``compare_paired`` are
deliberately not exposed here, and the JSON carries no rate, difference or reference/candidate ordering. It
never loads a model, uses a prompt or an answer, or contacts a service.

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
# Three of the calibration reader's admission checks are reused unchanged: the artifact schema check, the
# EvalPlus pass-rule check and the sibling summary.json check. The two readers do NOT accept the same set
# of records: this one also refuses any run that is not scored as a whole, the perplexity reference, and
# records without full identity, and it has none of the calibration reader's "withheld" outcomes.
from infergrade.capability_calibration import (PERPLEXITY_BENCHMARK_ID, _bundle_summary_errors,
                                               _evalplus_artifact_errors, load_json_documents)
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
    "run_not_scored",
    "missing_identity",
    "non_binary_item_scores",
    "no_scored_items",
)
REFUSAL_REASONS = READER_REASONS + paired_analysis.REFUSAL_REASONS
RELATIONS = ("same_model_same_file", "same_file_different_reference", "same_model_different_quant",
             "same_model_quant_unconfirmed", "cross_model", "model_unrecorded")
RELATION_TEXT = {
    "same_model_same_file": "same model reference and the same file hash",
    "same_file_different_reference": "same file hash; the model references differ as recorded",
    "same_model_different_quant": "same model reference, different quantization labels",
    "same_model_quant_unconfirmed": "same model reference; quantization labels not distinguishable",
    "cross_model": "DIFFERENT MODEL REFERENCES: the runs record different model references (not verified "
                   "against the files)",
    "model_unrecorded": "model reference not recorded in at least one run",
}
SAME_MODEL_NOTE = ("The model reference is what each run was given, not verified: describe any difference as "
                   "between these two files.")
SAME_FILE_NOTE = "The file hash is what each run recorded; it was not recomputed here."
UNRELATED_NOTE = "Describe any difference as between these two files."
# Run-level states. Anything else recorded as a state is printed as "unrecognised", never quoted.
_RUN_STATES = ("scored", "failed", "partial", "degraded", "not_comparable", "skipped", "not_yet_benchmarked")
_UNSCORED_SIBLING_STATUSES = ("failed", "partial", "degraded", "not_comparable")
_BUDGET_FIELD = "tasks.output_token_budget"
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
    unreadable = _unreadable_json_files(path)
    if not records:
        raise InputError("no capability run records were found in a run directory%s"
                         % (" (%d JSON file(s) could not be read)" % unreadable if unreadable else ""))
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    unidentified = 0
    for record in records:
        benchmark_id = _public_id(_mapping(record.get("protocol")).get("task_version"))
        if benchmark_id is None:
            unidentified += 1
        else:
            by_id.setdefault(benchmark_id, []).append(record)
    return {"benchmarks": by_id, "capability_runs": len(records), "unidentified_records": unidentified,
            "unreadable_json_files": unreadable}


def _unreadable_json_files(path: str) -> int:
    """How many ``*.json`` files under ``path`` ``load_json_documents`` skipped because they do not parse.

    That loader drops such a file without a trace, so a corrupt ``capability_run.json`` would otherwise
    only show up as a benchmark the other run alone holds. Only the count is kept, never a path.
    """
    count = 0
    for root, _, filenames in os.walk(os.path.abspath(os.path.expanduser(path))):
        for name in filenames:
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(root, name), "r", encoding="utf-8") as handle:
                    json.load(handle)
            except (OSError, ValueError, TypeError):
                count += 1
    return count


def _artifact_errors(record: Dict[str, Any]) -> List[str]:
    return list(validate_current_capability_run_artifact(record) or _evalplus_artifact_errors(record))


def admission_errors(record: Dict[str, Any]) -> List[str]:
    """Errors from the calibration reader's schema, EvalPlus and sibling-summary checks; empty when none.

    The sibling ``summary.json`` check always runs for a record loaded from a bundle. It needs the
    ``bundle_summary`` attribute that ``load_json_documents`` attaches, so a plain dictionary gets the
    schema and EvalPlus checks only.
    """
    return _artifact_errors(record) or list(_bundle_summary_errors(record))


def run_not_scored(record: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Why this run did not score the benchmark as a whole, or None when it did.

    The record's own ``summary.state`` must be ``scored``. For a record loaded from a bundle, the sibling
    ``summary.json`` must also not mark the benchmark failed, partial, degraded or not comparable. Returns
    the state word and which of the two said so. Item-level states are not looked at here.
    """
    state = _mapping(record.get("summary")).get("state")
    if state != "scored":
        return {"state": state if state in _RUN_STATES else "unrecognised", "stated_by": "capability_run"}
    sibling = getattr(record, "bundle_summary", None)
    if isinstance(sibling, dict) and sibling.get("status") in _UNSCORED_SIBLING_STATUSES:
        return {"state": sibling["status"], "stated_by": "bundle_summary"}
    return None


def protocol_identity(record: Dict[str, Any]) -> Dict[str, Any]:
    """Everything that must match besides the scorer: the protocol block and the recorded generation fields.

    The generation fields are ``subject.generation_preset`` (today a preset id and ``max_tokens``),
    ``subject.generation_policy`` when a record has one, and the set of per-item ``output_token_budget``
    values when items carry one. Backend flags, the runtime build and the runner version are not included.
    """
    protocol = _mapping(record.get("protocol"))
    subject = _mapping(record.get("subject"))
    identity = {"protocol.%s" % key: value for key, value in protocol.items() if key not in _SCORER_KEYS}
    identity["subject.generation_preset"] = subject.get("generation_preset")
    identity["subject.generation_policy"] = subject.get("generation_policy")
    budgets = {json.dumps(_mapping(task).get("output_token_budget"), sort_keys=True, default=str)
               for task in record.get("tasks") or [] if _mapping(task).get("output_token_budget") is not None}
    identity[_BUDGET_FIELD] = sorted(budgets)
    return identity


def differing_fields(left: Dict[str, Any], right: Dict[str, Any]) -> List[str]:
    """Names of the identity fields that differ, judged exactly as the protocol fingerprint judges them.

    Values are compared by their JSON text, so 64 and 64.0 differ here just as they do in the fingerprint,
    and a mismatch always names at least one field. A name that is not a plain identifier prints as ``other``.
    """
    absent = object()
    names = set()
    for key in set(left) | set(right):
        a, b = left.get(key, absent), right.get(key, absent)
        if (a is absent) != (b is absent) or (a is not absent and _fingerprint(a) != _fingerprint(b)):
            names.add(key if _PUBLIC_ID.match(key) else "other")
    return sorted(names) or ["other"]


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
    """How the two records' ``subject.model`` blocks relate, and the canonical quantization label of each.

    The recorded file hash is looked at first: equal hashes mean the same file whatever the model
    references say. Otherwise the model references are compared as recorded, without regard to case; they
    are not verified against the files and nothing is inferred from a path. Quantization labels are the
    canonical ``quant_v1`` scheme or null.
    """
    sides = []
    for record in (record_a, record_b):
        model = _mapping(_mapping(record.get("subject")).get("model"))
        reference = model.get("model")
        label = model.get("quant_artifact_filename") or os.path.basename(str(model.get("quant_artifact") or ""))
        quant = quantization_identity(model.get("quantization_scheme"), label, None)
        digest = model.get("quant_artifact_sha256")
        scheme = quant["quantization_scheme"] if quant["canonicalization_status"] not in ("unknown", "conflict") else None
        sides.append({
            "model": reference.strip().casefold() if isinstance(reference, str) and reference.strip() else None,
            "quant": _public_id(scheme),
            "sha256": digest.strip().casefold() if isinstance(digest, str) and digest.strip() else None,
        })
    a, b = sides
    if a["sha256"] and a["sha256"] == b["sha256"]:
        # A reference recorded in one run only is also a difference as recorded.
        same_reference = a["model"] is not None and a["model"] == b["model"]
        relation = "same_model_same_file" if same_reference else "same_file_different_reference"
    elif a["model"] is None or b["model"] is None:
        relation = "model_unrecorded"
    elif a["model"] != b["model"]:
        relation = "cross_model"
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
    """The whitelisted counts. Nothing else of the ``describe_paired`` record's numbers is copied out."""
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
        errors = _artifact_errors(record)
        if errors:
            return _refusal(benchmark_id, "artifact_not_admissible", run=side, error_count=len(errors)), None
        unscored = run_not_scored(record)
        if unscored:
            return _refusal(benchmark_id, "run_not_scored", run=side, **unscored), None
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
    """Paired counts for one benchmark held by both runs, or a refusal with a stable ``reason``.

    Pass records loaded by :func:`load_run`. The sibling ``summary.json`` checks (a failed, partial,
    degraded or not comparable benchmark, and a missing or contradicting summary) rely on the
    ``bundle_summary`` attribute ``load_json_documents`` attaches to each record. Plain dictionaries do
    not have it, so for them those checks are skipped and only the record's own content is checked.
    """
    # Perplexity is a separate metric (lower is better, unbounded), never a pass/fail item outcome, even
    # when its one item's value is exactly 1.0. It is refused by id, not by the shape of its score.
    if benchmark_id == PERPLEXITY_BENCHMARK_ID or benchmark_evidence_exclusion_reason(benchmark_id):
        return _refusal(benchmark_id, "benchmark_excluded")
    relation = model_relation(record_a, record_b)
    # "claimed" at most: the model reference and the file hash are both as recorded, not verified here.
    lineage = "claimed" if relation["relation"].startswith("same_") else "unknown"
    try:
        arm_a, arm_b = _arms(benchmark_id, record_a, record_b)
        if arm_b is None:
            return arm_a
        described = paired_analysis.describe_paired(arm_a, arm_b, lineage=lineage)
    except paired_analysis.PairedInputError as exc:
        extra = {}
        if exc.reason == "protocol_mismatch":
            extra["differs"] = differing_fields(protocol_identity(record_a), protocol_identity(record_b))
        return _refusal(benchmark_id, exc.reason, **extra)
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
        # A whitelist, not the describe_paired record: its rate difference, direction, net change and
        # accuracies are left out, and its reference/candidate keys are named run_a/run_b here.
        "paired_counts": {
            "record_type": described["record_type"],
            "complete": described["complete"],
            "lineage": described["lineage"],
            "run_ids": {"run_a": described["run_ids"]["reference"], "run_b": described["run_ids"]["candidate"]},
            "panel_fingerprint": described["panel"]["panel_fingerprint"],
            "protocol_fingerprint": described["protocol_fingerprint"],
            "scorer_fingerprint": described["scorer_version"],
        },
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
        "runs": {side: {key: loaded[key] for key in ("capability_runs", "unidentified_records",
                                                      "unreadable_json_files")}
                 for side, loaded in (("a", side_a), ("b", side_b))},
        "benchmarks": [results[benchmark_id] for benchmark_id in wanted],
    }


def _relation_line(item: Dict[str, Any]) -> str:
    text = RELATION_TEXT[item["relation"]]
    quants = item["quantization"]
    if item["relation"] == "same_model_different_quant":
        text += " (A %s, B %s)" % (quants["a"], quants["b"])
    if item["relation"] == "same_file_different_reference":
        note = SAME_FILE_NOTE
    elif item["relation"].startswith("same_model"):
        note = SAME_MODEL_NOTE
    else:
        note = UNRELATED_NOTE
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
            if item.get("run"):
                state = ": %s" % item["state"] if item.get("state") else ""
                detail += " (run %s%s)" % (item["run"].upper(), state)
            lines.append("  %s: %s%s" % (item["benchmark_id"], item["reason"], detail))
    for side in ("a", "b"):
        skipped = result["runs"][side]["unidentified_records"]
        if skipped:
            lines.append("Run %s holds %d capability run record(s) that name no benchmark; they were not read."
                         % (side.upper(), skipped))
        unreadable = result["runs"][side]["unreadable_json_files"]
        if unreadable:
            lines.append("Run %s holds %d JSON file(s) that could not be read; a benchmark saved in one of them "
                         "is not counted as held by this run." % (side.upper(), unreadable))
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
