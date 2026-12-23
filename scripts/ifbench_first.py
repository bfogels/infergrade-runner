#!/usr/bin/env python3
"""Run one attempt or verify the first private IFBench Spark cell. No provisioning or export."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ifbench_pilot as pilot


class Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes unrecognized arguments and their values.
        super().error("invalid arguments, see --help")


def prepared(packet_dir, cache):
    from ifbench_prepare import check

    paths = check(packet_dir, cache, command="verify")
    pilot.require(paths["status"] == "verified", "assets not verified")
    return paths


def first(args):
    pilot.require(pilot.ORDER[0] == ("small", 1) and pilot.COUNT == 300 and
                  pilot.pins.MODELS["small"]["label"] == "spark-x2.6-4b-q4" and
                  pilot.pins.SETUPS["small"]["gpus"] == "0", "unexpected first cell")
    paths = prepared(args.packet_dir, args.cache)
    cache = Path(paths["cache"])
    output = cache.with_name(cache.name + "-first")
    pilot.require(not output.is_symlink(), "linked evidence folder")
    request = argparse.Namespace(command=args.command, packet=Path(paths["packet"]), cache=cache,
                                 binary=Path(paths["binary"]), models=Path(paths["models"]),
                                 output=output, destination=None)
    # campaign audits and regrades before releasing the locks, including on rerun.
    report = pilot.campaign(request, first_only=True)
    row, *later = report["cells"]
    pilot.require(row["cell"] == 0 and len(later) == len(pilot.ORDER) - 1 and
                  all(cell["state"] == "not_started" for cell in later), "unexpected campaign")
    remaining = row["unfinished"]
    pilot.require(pilot.natural(remaining) and remaining <= pilot.COUNT, "invalid count")
    if row["state"] == "incomplete":
        print(f"Spark incomplete, {remaining} unanswered. Keep the private folder for review.")
        return 3
    pilot.require(row["state"] == "complete" and remaining == 0 and row["answered"] == pilot.COUNT
                  and row["regrade"] == "both_identical", "unverified first cell")
    summary = row["summary"]
    strict, loose = (summary["scores"][metric]["passed"] for metric in
                     ("prompt_level_strict", "prompt_level_loose"))
    capped, empty, reasoning = (summary[key] for key in ("hit_token_cap", "empty_answers", "items_with_reasoning"))
    seconds, tokens = row["seconds_charged"], row["output_tokens"]
    pilot.require(summary["graded"] == pilot.COUNT and all(
        pilot.natural(n) and n <= pilot.COUNT for n in (strict, loose, capped, empty, reasoning))
        and pilot.natural(seconds) and pilot.natural(tokens), "invalid summary")
    print("Spark pilot verified, 300/300 answered. Later cells unstarted.")
    print(f"IFBench strict {strict}/300, loose {loose}/300. Both regrades agreed.")
    print(f"{capped} capped, {empty} empty, {reasoning} with reasoning. Thinking requested on.")
    print(f"{seconds} s charged across attempts, {seconds / pilot.COUNT:.2f} s/task, "
          f"{tokens / pilot.COUNT:.1f} output tokens/task.")
    return 0


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False, prog="ifbench_first.py")
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--packet-dir", type=Path, default=Path("~/infergrade-4090/packet-a"))
    parser.add_argument("--cache", type=Path, default=Path("~/infergrade-4090/spark-cache"),
                        help="prepared cache, private evidence saved alongside with suffix -first")
    args = parser.parse_args(argv)
    previous = os.umask(0o077)
    try:
        args.packet_dir = args.packet_dir.expanduser()
        args.cache = args.cache.expanduser()
        return first(args)
    except (Exception, KeyboardInterrupt):
        # Even unexpected tool errors can include private paths or response text.
        print("Spark pilot stopped. Check prepared assets and preserve any private evidence.", file=sys.stderr)
        return 2
    finally:
        os.umask(previous)


if __name__ == "__main__":
    sys.exit(main())
