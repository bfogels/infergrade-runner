#!/usr/bin/env python3
"""Stop a branch from making hard-to-change code harder to change.

Compares the working tree with the commit where the branch left its base, so
code that is already large may stay as it is. There is no baseline file to
update or to conflict over. Run it before opening a PR:

    python3 scripts/check_code_health.py

The same file is kept in infergrade-hub and infergrade-runner.
"""
import argparse
import ast
import subprocess
import sys
from collections import namedtuple
from pathlib import PurePosixPath

# Chosen by replaying three weeks of merges in both repositories, so that the
# check stops the worst changes and not most changes.
MAX_COMPLEXITY = 25
MAX_FILE_LINES = 1500
FILE_GROWTH = 100

SOURCE = {".py", ".js", ".mjs", ".rs", ".css"}
SKIPPED_FOLDERS = {"tests", "navigation-tests", "third_party", "node_modules", "docs"}
BRANCHES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.comprehension)
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

Function = namedtuple("Function", "name line complexity")


def git(*args):
    return subprocess.run(("git",) + args, check=True, stdout=subprocess.PIPE).stdout.decode("utf-8", "replace")


def is_product_source(path):
    """Leave out tests, vendored code and documents."""
    path = PurePosixPath(path)
    return (path.suffix in SOURCE and not SKIPPED_FOLDERS.intersection(path.parts)
            and not path.name.startswith("test_") and ".test." not in path.name)


def complexity(function):
    """Count one, plus one for each branch, loop, handler and comprehension.

    A nested function is counted on its own and not in the one around it.
    """
    total, waiting = 1, list(ast.iter_child_nodes(function))
    while waiting:
        node = waiting.pop()
        if isinstance(node, FUNCTIONS + (ast.ClassDef,)):
            continue
        total += isinstance(node, BRANCHES)
        waiting.extend(ast.iter_child_nodes(node))
    return total


def functions(source):
    """Return every function by its qualified name, or none if Python cannot read the file."""
    found = {}

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            named = isinstance(child, FUNCTIONS + (ast.ClassDef,))
            name = prefix + child.name if named else prefix
            if isinstance(child, FUNCTIONS):
                found[name] = Function(child.name, child.lineno, complexity(child))
            visit(child, name + "." if named else prefix)

    try:
        visit(ast.parse(source), "")
    except SyntaxError:
        return {}
    return found


def moved_functions(before, after):
    """Highest complexity, by bare name, of functions that left their old place."""
    moved = {}
    for path, source in before.items():
        if path.endswith(".py"):
            left = functions(source)
            for name in set(left) - set(functions(after.get(path, ""))):
                old = left[name]
                moved[old.name] = max(old.complexity, moved.get(old.name, 0))
    return moved


def problems(before, after):
    """Compare two {path: source} snapshots of the changed files."""
    found, moved = [], moved_functions(before, after)
    for path, source in sorted(after.items()):
        lines, old_lines = len(source.splitlines()), len(before.get(path, "").splitlines())
        if lines > max(MAX_FILE_LINES, old_lines + FILE_GROWTH):
            found.append(
                f"{path}: {lines} lines, was {old_lines}. A file over {MAX_FILE_LINES} lines may grow by "
                f"{FILE_GROWTH} in one branch. Put the new behavior in its own module and call it from here.")
        if not path.endswith(".py"):
            continue
        earlier = functions(before.get(path, ""))
        for name, function in functions(source).items():
            old = earlier[name].complexity if name in earlier else moved.get(function.name, 0)
            if function.complexity > max(MAX_COMPLEXITY, old):
                was = f"was {old}" if old else "new"
                found.append(
                    f"{path}:{function.line}: {name} has complexity {function.complexity}, {was}, limit "
                    f"{MAX_COMPLEXITY}. Move a whole decision into a helper that can be tested alone. "
                    "Do not split it only to pass this check.")
    return found


def snapshots(base):
    """Read the changed product files at the branch point and in the working tree."""
    start = git("merge-base", base, "HEAD").strip()
    changed = git("diff", "--no-renames", "--name-only", "-z", start).split("\0")
    changed += git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
    paths = sorted({path for path in changed if path and is_product_source(path)})
    existed = set(git("ls-tree", "-r", "--name-only", "-z", start).split("\0"))
    before = {path: git("show", f"{start}:{path}") for path in paths if path in existed}
    after = {}
    for path in paths:
        try:
            with open(path, encoding="utf-8", errors="replace") as file:
                after[path] = file.read()
        except FileNotFoundError:
            pass
    return before, after


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="origin/develop", help="branch this work will merge into")
    base = parser.parse_args(argv).base
    try:
        before, after = snapshots(base)
    except subprocess.CalledProcessError:
        print(f"Cannot compare with {base}. Fetch it first, with its history.", file=sys.stderr)
        return 2
    found = problems(before, after)
    print("\n".join(found) if found else f"Code health: {len(after)} changed source files, no new problems.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
