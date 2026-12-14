#!/usr/bin/env python3
"""Audit capability-score headroom from result or summary JSON artifacts."""

import argparse
import json
import sys

from infergrade.capability_calibration import (
    audit_capability_observations,
    extract_calibration_observations,
    load_json_documents,
    policy_for_score_version,
    policy_for_benchmark_id,
)
from infergrade.benchmark_catalog import load_capability_catalog


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="JSON files or directories to scan")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--score-version")
    target.add_argument("--benchmark-id")
    parser.add_argument("--output")
    parser.add_argument("--fail-unready", action="store_true")
    args = parser.parse_args()
    observations = extract_calibration_observations(
        load_json_documents(args.paths),
        score_version=args.score_version,
        benchmark_id=args.benchmark_id,
    )
    if args.score_version:
        target_id = args.score_version
    else:
        # Only admitted, scored observations can choose the version; rejected or withheld rows never do.
        eligible = {}
        for item in observations:
            if (item.get("benchmark_id") == args.benchmark_id
                    and item.get("admission_status") not in ("rejected", "withheld")
                    and isinstance(item.get("score_version"), str)):
                eligible[item["score_version"]] = eligible.get(item["score_version"], 0) + 1
        if len(eligible) > 1:
            error = {
                "error": "ambiguous_benchmark_versions",
                "benchmark_id": args.benchmark_id,
                "eligible_version_count": len(eligible),
                "eligible_versions": [{"score_version": version, "observation_count": eligible[version]}
                                      for version in sorted(eligible)],
                "guidance": "Re-run with --score-version set to one of eligible_versions.",
            }
            encoded = json.dumps(error, indent=2, sort_keys=True) + "\n"
            if args.output:
                with open(args.output, "w", encoding="utf-8") as handle:
                    handle.write(encoded)
            else:
                sys.stdout.write(encoded)
            sys.stderr.write("ambiguous: %d admitted score versions for %s; use --score-version\n"
                             % (len(eligible), args.benchmark_id))
            return 3
        target_id = next(iter(eligible), "benchmark:%s:unknown" % args.benchmark_id)
    catalog = load_capability_catalog()
    report = audit_capability_observations(
        observations,
        target_id,
        catalog=catalog,
        policy=(
            policy_for_score_version(args.score_version, catalog=catalog)
            if args.score_version
            else policy_for_benchmark_id(args.benchmark_id, catalog=catalog)
        ),
    )
    if args.benchmark_id:
        report["benchmark_id"] = args.benchmark_id
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(encoded)
    else:
        sys.stdout.write(encoded)
    return 2 if args.fail_unready and not report["headline_ready"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
