#!/usr/bin/env python3
"""Export the InferGrade Runner contract bundle."""

import argparse
import sys
from pathlib import Path
from typing import Optional

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
RUNNER_SRC = SCRIPT_ROOT / "python" / "runner-core" / "src"
if str(RUNNER_SRC) not in sys.path:
    sys.path.insert(0, str(RUNNER_SRC))

from infergrade import settings_rule
from infergrade.contracts import export_contract_bundle, load_contract_manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for contract export."""
    parser = argparse.ArgumentParser(prog="export_contract_bundle")
    parser.add_argument(
        "--output-dir",
        help="Optional export root. Defaults to dist/contracts under the repo root.",
    )
    return parser


def settings_rule_problem(root: Optional[Path] = None) -> Optional[str]:
    """Why the manifest's settings rule is not the one that this Runner's module implements, or None. The Hub pins the vectors by this version."""
    declared = (load_contract_manifest(root).get("settings_rule") or {}).get("version")
    if declared != settings_rule.RULE:
        return "the contract manifest names settings rule %s, and infergrade.settings_rule is %s" % (declared, settings_rule.RULE)
    return None


def main() -> int:
    """Export the contract bundle and print the bundle directory."""
    args = build_parser().parse_args()
    problem = settings_rule_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 1
    bundle_dir = export_contract_bundle(output_dir=Path(args.output_dir) if args.output_dir else None)
    print(bundle_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
