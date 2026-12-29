#!/usr/bin/env python3
"""Run the Python tests in several processes and report them as one run.

    python3 scripts/run_tests.py                      every test
    python3 scripts/run_tests.py test_api_auth        one file, or several

Large test files are divided between processes, so the slowest file does not
set the time. Set PYTHONPATH as for unittest. The same file is kept in
infergrade-hub and infergrade-runner.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("services/api/tests", "python/runner-core/tests")
PART_BYTES = 25_000


def test_folder():
    return next(ROOT / folder for folder in FOLDERS if (ROOT / folder).is_dir())


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def run_part(module, part, parts, report):
    """Run every parts-th test of one module in this process."""
    # A shell starts background jobs with Ctrl-C ignored, which breaks tests of it.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Match "python3 -m unittest discover": tests first, then the checkout.
    sys.path[0:1] = [str(test_folder()), str(ROOT)]
    tests = list(flatten(unittest.defaultTestLoader.loadTestsFromName(module)))
    result = unittest.TextTestRunner().run(unittest.TestSuite(tests[part::parts]))
    Path(report).write_text(json.dumps({
        "found": len(tests), "ran": result.testsRun, "skipped": len(result.skipped), "ok": result.wasSuccessful()}))


def start_part(job):
    """Run one part in a new process. Return its report, or None if it left none, and its output."""
    module, part, parts = job
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder, "report.json")
        done = subprocess.run(
            [sys.executable, __file__, module, "--part", f"{part}/{parts}", "--report", str(report)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace")
        data = json.loads(report.read_text()) if report.is_file() and done.returncode == 0 else None
    return module, data, done.stdout


def plan(files):
    """Divide files by size, largest first. Parts of one file stay complete between them."""
    jobs = []
    for file in sorted(files, key=lambda file: (-file.stat().st_size, file.name)):
        parts = 1 + file.stat().st_size // PART_BYTES
        jobs += [(file.stem, part, parts) for part in range(parts)]
    return jobs


def summarize(results):
    """Return the final lines and whether the run passed."""
    found, ran, skipped, broken = {}, {}, 0, 0
    for module, data, _ in results:
        if data is None:
            broken += 1
            continue
        found[module] = data["found"]
        ran[module] = ran.get(module, 0) + data["ran"]
        skipped += data["skipped"]
        broken += not data["ok"]
    # A class that skips itself in setUpClass runs fewer tests than were found.
    missing = sorted(module for module in found if ran[module] > found[module] or not found[module])
    total = sum(ran.values())
    passed = not broken and not missing and total > 0
    note = f" (skipped={skipped})" if skipped else ""
    lines = [f"No tests, or repeated tests, in {module}" for module in missing]
    return total, lines + ["OK" + note if passed else f"FAILED (parts={broken})"], passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="test files, with or without .py")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2))
    parser.add_argument("--part", help=argparse.SUPPRESS)
    parser.add_argument("--report", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.part:
        part, parts = map(int, options.part.split("/"))
        run_part(options.modules[0], part, parts, options.report)
        return 0
    files = sorted(test_folder().glob("test_*.py"))
    if options.modules:
        wanted = {Path(re.sub(r"\.py$", "", name)).name for name in options.modules}
        files = [file for file in files if file.stem in wanted]
        if len(files) != len(wanted):
            parser.error("no such test file: " + ", ".join(sorted(wanted - {file.stem for file in files})))
    started = time.monotonic()
    with ThreadPoolExecutor(options.jobs) as pool:
        results = list(pool.map(start_part, plan(files)))
    for module, data, output in results:
        if data is None or not data["ok"]:
            print(f"==> {module}\n{output}", file=sys.stderr)
    total, lines, passed = summarize(results)
    # local_ci.py reads this summary, which has the form that unittest prints.
    print(f"Ran {total} tests in {time.monotonic() - started:.3f}s\n\n" + "\n".join(lines), file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
