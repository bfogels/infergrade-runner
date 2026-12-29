#!/usr/bin/env python3
"""Run the Python tests in several processes and report them as one run.

    python3 scripts/run_tests.py                      every test
    python3 scripts/run_tests.py test_api_auth        one file, or several

Large test files are divided between processes, so the slowest file does not
set the time. The run fails if a test fails, if a file cannot be loaded, holds
no tests or goes over the time limit, or if fewer tests ran than were found,
or if the parts of a file did not find the same tests in the same order.
Set PYTHONPATH as for unittest. HOME and the cache folders are left as they are.
"""
import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("services/api/tests", "python/runner-core/tests")
PART_BYTES = 25_000

LOCK = threading.Lock()
RUNNING = set()
STOPPED = threading.Event()


def test_folder():
    return next(ROOT / folder for folder in FOLDERS if (ROOT / folder).is_dir())


def find_modules(folder, package=""):
    """Map module names to files by the rules of "python3 -m unittest discover", without importing anything."""
    found = {}
    for path in sorted(folder.iterdir()):
        if path.is_dir() and path.name.isidentifier() and (path / "__init__.py").is_file():
            found[package + path.name] = path / "__init__.py"
            found.update(find_modules(path, package + path.name + "."))
        elif path.is_file() and path.match("test*.py") and path.stem.isidentifier():
            found[package + path.stem] = path
    return found


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def owners(test):
    """The names under which unittest records that a whole class or module skipped itself."""
    kind = type(test)
    return {"setUpClass (%s.%s)" % (kind.__module__, kind.__qualname__), "setUpModule (%s)" % kind.__module__}


def load_part(module, part, parts):
    """Return every test of one module, and every parts-th one, which are the ones to run."""
    tests = list(flatten(unittest.defaultTestLoader.loadTestsFromName(module)))
    return tests, tests[part::parts]


def run_part(module, part, parts, report):
    """Run every parts-th test of one module in this process."""
    # A shell starts background jobs with Ctrl-C ignored, which breaks tests of it.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    # Match "python3 -m unittest discover": tests first, then the checkout.
    sys.path[0:1] = [str(test_folder()), str(ROOT)]
    tests, chosen = load_part(module, part, parts)
    # Asked before the run: a suite lets go of its tests as it runs them.
    owned = [owners(test) for test in chosen]
    order = hashlib.sha256(json.dumps([test.id() for test in tests]).encode()).hexdigest()
    result = unittest.TextTestRunner().run(unittest.TestSuite(chosen))
    # A class that skips itself in setUpClass is one skip, and its tests do not count as run.
    whole = {test.id() for test, _ in result.skipped if not isinstance(test, unittest.TestCase)}
    Path(report).write_text(json.dumps({
        "found": len(tests), "order": order, "package": hasattr(sys.modules.get(module), "__path__"),
        "ran": result.testsRun, "excused": sum(bool(names & whole) for names in owned),
        "skipped": len(result.skipped) - len(whole), "whole": sorted(whole),
        "failures": len(result.failures) + len(result.unexpectedSuccesses), "errors": len(result.errors),
        "ok": result.wasSuccessful()}))


def stop(child):
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def start_part(job, limit):
    """Run one part in a new process. Return its module, seconds, report (None if it left none), output and a note."""
    module, part, parts = job
    started, note, data = time.monotonic(), "", None
    with tempfile.TemporaryDirectory() as folder:
        report, printed = Path(folder, "report.json"), Path(folder, "output")
        with printed.open("wb") as output:
            with LOCK:
                if STOPPED.is_set():
                    return module, 0.0, None, "", "not started"
                # Its own process group, so that whatever a hung test started is stopped too.
                child = subprocess.Popen(
                    [sys.executable, __file__, module, "--part", f"{part}/{parts}", "--report", str(report)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
                RUNNING.add(child)
            try:
                child.wait(limit)
            except subprocess.TimeoutExpired:
                stop(child)
                child.wait()
                note = "stopped after %g s" % limit
            finally:
                with LOCK:
                    RUNNING.discard(child)
        if report.is_file() and child.returncode == 0:
            data = json.loads(report.read_text())
        elif not note:
            note = "ended without a report, exit code %d" % child.returncode
        text = printed.read_text(encoding="utf-8", errors="replace")
    return module, time.monotonic() - started, data, text, note


def plan(modules):
    """Divide modules by file size, largest first. Parts of one module stay complete between them."""
    jobs = []
    sizes = {module: file.stat().st_size for module, file in modules.items()}
    for module in sorted(sizes, key=lambda module: (-sizes[module], module)):
        parts = 1 + sizes[module] // PART_BYTES
        jobs += [(module, part, parts) for part in range(parts)]
    return jobs


def add_up(parts):
    """Return the counts of one module, and what is wrong with it apart from failed tests."""
    reports = [data for _, _, data, _, _ in parts if data]
    total = {key: sum(data[key] for data in reports) for key in ("ran", "excused", "skipped", "failures", "errors")}
    total["skipped"] += len({name for data in reports for name in data["whole"]})
    total["ok"] = len(reports) == len(parts) and all(data["ok"] for data in reports)
    notes = sorted({note for *_, note in parts if note})
    # Each part takes its share of the list that it found itself, so shares fit together only if the lists are equal.
    if len({(data["found"], data["order"]) for data in reports}) > 1:
        notes.append("its %d parts found different tests, or another order" % len(parts))
    if total["ok"]:
        found, done = max(data["found"] for data in reports), total["ran"] + total["excused"]
        # A package is looked at because its __init__.py may hold tests, but it need not.
        if not found and not reports[0]["package"]:
            notes.append("no tests found")
        elif done != found:
            notes.append("ran %d of the %d tests found" % (done, found))
    total["ok"] = total["ok"] and not notes
    return total, "; ".join(notes)


def show(module, parts, total, note):
    seconds = sum(part[1] for part in parts)
    if total["ok"]:
        print("ok      %6.1f s  %s (%d tests)" % (seconds, module, total["ran"]), file=sys.stderr, flush=True)
        return
    for _, _, data, output, _ in parts:
        if data is None or not data["ok"]:
            print("==> %s\n%s" % (module, output), file=sys.stderr)
    print("FAILED  %6.1f s  %s%s" % (seconds, module, note and ": " + note), file=sys.stderr, flush=True)


def summarize(modules):
    """Return the number of tests that ran, the last line and whether the run passed."""
    ran, skipped, failures, errors = (sum(total[key] for total, _ in modules.values())
                                      for key in ("ran", "skipped", "failures", "errors"))
    failed = sorted(module for module, (total, _) in modules.items() if not total["ok"])
    if not failed and ran:
        return ran, "OK" + (" (skipped=%d)" % skipped if skipped else ""), True
    names = ", ".join(module + (modules[module][1] and " (%s)" % modules[module][1]) for module in failed)
    counts = "modules=%d, failures=%d, errors=%d, skipped=%d" % (len(failed), failures, errors, skipped)
    return ran, "FAILED (%s): %s" % (counts, names or "no test ran"), False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("modules", nargs="*", help="test files, with or without .py")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes at a time")
    parser.add_argument("--limit", type=float, default=900, help="seconds that one process may take")
    parser.add_argument("--part", help=argparse.SUPPRESS)
    parser.add_argument("--report", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    if options.part:
        part, parts = map(int, options.part.split("/"))
        run_part(options.modules[0], part, parts, options.report)
        return 0
    chosen = find_modules(test_folder())
    if options.modules:
        wanted = {Path(re.sub(r"\.py$", "", name)).name for name in options.modules}
        chosen = {module: file for module, file in chosen.items() if {module, module.split(".")[-1]} & wanted}
        unknown = wanted - set(chosen) - {module.split(".")[-1] for module in chosen}
        if unknown:
            parser.error("no such test file: " + ", ".join(sorted(unknown)))
    # A shell that starts this with "&" makes it ignore Ctrl-C. A plain kill has to stop the tests as well.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    started, jobs = time.monotonic(), plan(chosen)
    waiting, modules = {module: (parts, []) for module, _, parts in jobs}, {}
    pool = ThreadPoolExecutor(max(1, options.jobs))
    try:
        for done in as_completed([pool.submit(start_part, job, options.limit) for job in jobs]):
            result = done.result()
            parts, finished = waiting[result[0]]
            finished.append(result)
            if len(finished) == parts:
                modules[result[0]] = add_up(finished)
                show(result[0], finished, *modules[result[0]])
    except KeyboardInterrupt:
        with LOCK:
            STOPPED.set()
            for child in RUNNING:
                stop(child)
        print("Stopped before the end.", file=sys.stderr)
        return 130
    ran, last, passed = summarize(modules)
    # Scripts read this summary, which has the form that unittest prints.
    print("\nRan %d tests in %.3fs\n\n%s" % (ran, time.monotonic() - started, last), file=sys.stderr)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
