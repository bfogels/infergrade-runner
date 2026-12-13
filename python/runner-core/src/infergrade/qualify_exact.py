"""Private, local qualification of the frozen exact-answer candidate."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from infergrade.adapters.llama_cpp import (
    LlamaCppAdapter, _uses_native_direct_answer_server,
    REASONING_EXACT_ANSWER_GENERATION_CONSTRAINT_ID,
)
from infergrade.answer_constraints import exact_constraint
from infergrade.utils import stable_hash
from infergrade.models import RunRequest
from infergrade.profiles import DIRECT_ANSWER_GENERATION_PRESET
from infergrade.reasoning_exact_v2 import CORPUS_SHA256, cases, grade


def _verified(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("SHA-256 mismatch for %s" % path.name)
    return str(path.resolve())


def _expected_constraint(case):
    name, grammar = exact_constraint(case["prompt"])
    return {
        "constraint_protocol_id": REASONING_EXACT_ANSWER_GENERATION_CONSTRAINT_ID,
        "constraint_id": name,
        "grammar_sha256": stable_hash(grammar, length=64),
        "enforcement_state": "requested_unverified",
    }


def _evaluate(adapter, request):
    rows = []
    allowed = ("PATH", "HOME", "TMPDIR", "TEMP", "TMP", "SystemRoot", "LANG", "LC_ALL")
    environment = {key: os.environ[key] for key in allowed if key in os.environ}
    with adapter.capability_server_session(child_environment=environment):
        canary_size = len(cases("canary"))
        for case in cases(request.tier):
            reply = adapter.generate_text(
                request, case["prompt"], max_tokens=16, answer_constraint=exact_constraint(case["prompt"])
            )
            constraint = reply.get("generation_constraint_receipt")
            stop = reply.get("stop_type")
            truncated = stop in ("limit", "length", "max_tokens")
            if (
                reply.get("status") != "completed" or constraint != _expected_constraint(case)
                or (stop != "stop" and not truncated)
                or reply.get("token_budget_exhausted") is not truncated
                or not isinstance(reply.get("text"), str)
            ):
                raise RuntimeError("Incomplete constrained generation for " + case["task_id"])
            rows.append({
                "task_id": case["task_id"],
                "family": case["family"],
                "answer_type": case["answer_type"],
                "stop_type": stop,
                "text": reply["text"],
                "grade": "invalid" if truncated else grade(case, reply["text"]),
                "truncated": truncated,
                "constraint": constraint,
            })
            if len(rows) == canary_size:
                # Four canary items per answer type. Fail closed on a majority
                # of malformed replies in even one format.
                invalid = Counter(row["answer_type"] for row in rows if row["grade"] == "invalid")
                if any(count > 2 for count in invalid.values()):
                    raise RuntimeError("Canary format failure, invalid counts: %s" % dict(invalid))
    return rows


def _family_summary(rows, tier):
    """Expose response collapse even when a balanced binary check scores 50%."""
    fixture = cases(tier)
    families = {}
    for family in sorted({case["family"] for case in fixture}):
        group = [row for row in rows if row["family"] == family]
        keys = Counter(case["answer"].lower() for case in fixture if case["family"] == family)
        total = sum(keys.values())
        if len(group) != total:
            raise ValueError("Incomplete qualification family: " + family)
        baseline = max(keys.values())
        correct = sum(row["grade"] == "correct" for row in group)
        responses = Counter(row["text"].strip().lower() for row in group if row["grade"] != "invalid")
        valid = sum(responses.values())
        peak = max(responses.values(), default=0)
        families[family] = {
            "total": total,
            "correct": correct,
            "invalid": total - valid,
            "truncated": sum(row["truncated"] for row in group),
            "distinct_valid_answers": len(responses),
            "valid": valid,
            "most_frequent_valid_count": peak,
            "valid_answer_concentration": peak / valid if valid else None,
            "key_baseline_correct": baseline,
            "key_baseline_accuracy": baseline / total,
            "accuracy_minus_key_baseline": (correct - baseline) / total,
        }
    return families


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-run", action="store_true", required=True)
    parser.add_argument("--tier", choices=("canary", "standard", "gold"), required=True)
    parser.add_argument("--model", required=True)
    for name in ("weights", "server"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true",
                        help="Write provenance and aggregates only, omitting item records and generated text")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new private output file")
    request = RunRequest(
        model=args.model, backend="llama.cpp", execution_mode="local_native",
        simulate=False, upload=False, tier=args.tier, generation_preset=DIRECT_ANSWER_GENERATION_PRESET,
        quant_artifact=_verified(args.weights, args.weights_sha256),
        llama_cpp_server_path=_verified(args.server, args.server_sha256),
    )
    if not _uses_native_direct_answer_server(request):
        parser.error("Requires a supported native direct-answer chat model")
    rows = _evaluate(LlamaCppAdapter(), request)
    report = {
        "purpose": "local_qualification_only",
        "benchmark_id": "reasoning_exact_answer_v2",
        "corpus_sha256": CORPUS_SHA256,
        "tier": args.tier,
        "model_label": args.model,
        "weights_sha256": args.weights_sha256,
        "server_executable_sha256": args.server_sha256,
        "generation_preset": request.generation_preset,
        "max_tokens": 16,
        "counts": Counter(row["grade"] for row in rows),
        "families": _family_summary(rows, args.tier),
    }
    if not args.summary_only:
        report["items"] = rows
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("counts", "families")}))


if __name__ == "__main__":
    main()
