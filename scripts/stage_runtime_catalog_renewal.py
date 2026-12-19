#!/usr/bin/env python3
"""Stage a same-targets renewal in catalog-source.json. Signs nothing.

Advances only the snapshot and timestamp versions and expiries, then runs the
release workflow's keyless checks on the result. Timestamps may live at most 31
days, so stage shortly before signing. Merging the change to main reserves the
versions; restage with new ones if the window passes after that.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
DAY = 24 * 60 * 60
_spec = importlib.util.spec_from_file_location(
    "build_runtime_catalog_stage", Path(__file__).with_name("build_runtime_catalog.py"))
CATALOG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CATALOG)


def highest_versions(repo, source, active):
    """Highest snapshot and timestamp versions in the files or in the history of main and this branch.

    Covers a staged change that was later reverted. Only as complete as the local history, so
    check_catalog_reservations.py on a full checkout of the staged commit stays the authority.
    """
    highest = {role: max(source["versions"][role], active[role]) for role in ("snapshot", "timestamp")}
    path = "runtime/catalog/catalog-source.json"

    def git(*args):
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
        return done.stdout if done.returncode == 0 else ""

    refs = ["HEAD"] + (["origin/main"] if git("rev-parse", "--verify", "-q", "origin/main") else [])
    for commit in git("log", *refs, "--full-history", "-m", "--format=%H", "--", path).split():
        try:
            versions = json.loads(git("show", "%s:%s" % (commit, path)))["versions"]
            for role in highest:
                highest[role] = max(highest[role], int(versions[role]))
        except (ValueError, KeyError, TypeError):
            continue
    return highest


def staged_source(source, highest, now, *, timestamp_days=30, snapshot_days=90):
    """Return a copy of the source that stages the next unused versions."""
    staged = json.loads(json.dumps(source))
    for role in ("snapshot", "timestamp"):
        version = highest[role] + 1
        while role == "timestamp" and version in CATALOG.BURNED_TIMESTAMP_VERSIONS:
            version += 1
        staged["versions"][role] = version
    midnight = now - now % DAY
    ceiling = min(source["expires_unix"]["targets"], source["expires_unix"]["root"])
    staged["expires_unix"]["timestamp"] = min(midnight + timestamp_days * DAY, ceiling)
    staged["expires_unix"]["snapshot"] = min(midnight + snapshot_days * DAY, ceiling)
    staged["activation_status"] = "staged_candidate"
    return staged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestamp-days", type=int, default=30)
    parser.add_argument("--snapshot-days", type=int, default=90)
    parser.add_argument("--repo", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    path = args.repo / "runtime/catalog/catalog-source.json"
    signed = args.repo / "runtime/catalog/signed"
    original = path.read_bytes()
    active = {role: json.loads((signed / (role + ".json")).read_bytes())["signed"]["version"]
              for role in ("snapshot", "timestamp")}
    now = int(time.time())
    source = json.loads(original)
    staged = staged_source(source, highest_versions(args.repo, source, active), now,
                           timestamp_days=args.timestamp_days, snapshot_days=args.snapshot_days)
    path.write_text(json.dumps(staged, indent=2) + "\n", encoding="utf-8")
    try:
        proposed = CATALOG.preflight_renewal(path, signed, now)
    except BaseException:
        path.write_bytes(original)
        raise
    proposed["sign_before_utc"] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(
        proposed["expires_unix"]["timestamp"] - CATALOG.TIMESTAMP_MIN_LIFETIME_SECONDS))
    print(json.dumps(proposed, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
