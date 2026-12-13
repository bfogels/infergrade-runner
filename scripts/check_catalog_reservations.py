#!/usr/bin/env python3
"""Keyless reservation check for a same-targets renewal of generation 8.

Walks main's first-parent history from a fixed baseline and refuses a staged
or imported catalog whose (role, version) was ever bound to different inputs.
Historical blobs are parsed as JSON data or hashed; no historical code runs.

Scope (deliberately narrow): root and targets stay at the active generation 8
bytes; only snapshot and timestamp advance. Timestamp 9 is never available.
Assumes the release workflow is main's only signer (#776 on main); signatures
made from inputs that never reached main are invisible here.
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time

BASELINE = "058b513dad3bd66f746135f46edba4e260ce7d23"  # #425 on first-parent main
RENEWAL_TARGETS_VERSION = 8
SOURCE = "runtime/catalog/catalog-source.json"
SIGNED = "runtime/catalog/signed/%s.json"
BOUND = {  # blob IDs that join every intent inside a staged window
    "root": "runtime/catalog/roots/production-v1.json",
    "script": "scripts/build_runtime_catalog.py",
    "workflow": ".github/workflows/runtime-catalog-release.yml",
}
ROLES = ("targets", "snapshot", "timestamp")  # upstream before downstream

_spec = importlib.util.spec_from_file_location(
    "build_runtime_catalog_current", Path(__file__).with_name("build_runtime_catalog.py"))
CATALOG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CATALOG)  # the current checkout only, never a historical blob


def _git(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    return result.stdout if result.returncode == 0 else None


def _digest(value):
    return hashlib.sha256(CATALOG.canonical_bytes(value)).hexdigest()


def _state(repo, commit):
    """One commit's source, signed files and bound blob IDs, read as data."""
    def blob(path):
        return _git(repo, "cat-file", "blob", "%s:%s" % (commit, path))

    raw = {role: blob(SIGNED % role) for role in ("root",) + ROLES}
    source = blob(SOURCE)
    if source is None or None in raw.values():
        raise ValueError("catalog metadata missing")
    bound = {}
    for key, path in BOUND.items():
        out = _git(repo, "rev-parse", "--verify", "-q", "%s:%s" % (commit, path))
        bound[key] = out.decode().strip() if out else None
    return {"source": json.loads(source), "raw": raw, "bound": bound,
            "signed": {r: json.loads(b)["signed"] for r, b in raw.items()}}


def _bindings(state):
    """Keys that must map to one digest across history, plus staged roles.

    ("fields", role, v): selected source fields for v and its upstream fields.
    ("staged", role, v): the same plus bound blob IDs, only while v is above
                         the checked-in signed version (the staged window).
    ("signed", role, v): exact checked-in signed bytes at version v.
    activation_status is deliberately outside every intent.
    """
    source, versions, expiry = state["source"], state["source"]["versions"], state["source"]["expires_unix"]
    keys, staged = {}, set()
    upstream = {"root": hashlib.sha256(state["raw"]["root"]).hexdigest()}
    for role in ROLES:
        version = versions[role]
        if type(version) is not int or type(expiry[role]) is not int or type(versions["root"]) is not int:
            raise ValueError("%s version or expiry is not an integer" % role)
        fields = {"version": version, "expires_unix": expiry[role], "upstream": dict(upstream)}
        if role == "targets":
            fields["signing_environment"] = source.get("signing_environment", "review_candidate")
            fields["targets"] = source["targets"]
        keys[("fields", role, version)] = _digest(fields)
        signed_version = state["signed"][role]["version"]
        keys[("signed", role, signed_version)] = hashlib.sha256(state["raw"][role]).hexdigest()
        if version > signed_version:
            staged.add(role)
            keys[("staged", role, version)] = _digest({**fields, "bound": state["bound"]})
        upstream[role] = keys[("fields", role, version)]
    return keys, staged


def _import_problems(state):
    """With an active source, each signed payload must be rebuilt exactly from it."""
    source, raw, signed = state["source"], state["raw"], state["signed"]
    expected = {
        "targets": CATALOG.staged_targets_signed(source),
        "snapshot": CATALOG.staged_snapshot_signed(source, raw["targets"]),
        "timestamp": {
            "_type": "timestamp", "spec_version": CATALOG.SPEC_VERSION,
            "version": source["versions"]["timestamp"],
            "expires_unix": source["expires_unix"]["timestamp"],
            "meta": {"snapshot.json": CATALOG.meta_reference(
                source["versions"]["snapshot"], raw["snapshot"])},
        },
    }
    return ["imported %s payload differs from the active source" % role for role in ROLES
            if CATALOG.canonical_bytes(signed[role]) != CATALOG.canonical_bytes(expected[role])]


def reservation_problems(repo, head="HEAD", *, dispatch=True):
    """Return refusals for `head`; empty means the check passes.

    dispatch=True gates a signing dispatch (source must be staged_candidate
    with exactly snapshot and timestamp staged); dispatch=False checks an
    import or any other main commit.
    """
    shallow = _git(repo, "rev-parse", "--is-shallow-repository")
    if shallow != b"false\n":
        return ["full, non-shallow git history is required"]
    listing = _git(repo, "rev-list", "--first-parent", "--reverse", head)
    commits = listing.decode().split() if listing else []
    if BASELINE not in commits:
        return ["baseline %s is not on the first-parent history of %s" % (BASELINE[:12], head)]
    seen, diverged = {}, set()
    highest_signed = dict.fromkeys(ROLES, 0)
    for commit in commits[commits.index(BASELINE):]:
        try:
            state = _state(repo, commit)
            keys, staged = _bindings(state)
            for role in ROLES:
                version = CATALOG.require_metadata_int(state["signed"][role]["version"], role)
                highest_signed[role] = max(highest_signed[role], version)
        except (ValueError, KeyError, TypeError) as error:
            return ["unreadable catalog at %s: %s" % (commit[:12], error)]
        for key, digest in keys.items():
            if seen.setdefault(key, digest) != digest:
                diverged.add(key[1:])
    source, versions = state["source"], {r: state["source"]["versions"][r] for r in ROLES}
    problems = ["%s v%d was bound to different inputs in main history" % (role, version)
                for role, version in sorted(diverged) if versions.get(role) == version]
    if versions["timestamp"] in CATALOG.BURNED_TIMESTAMP_VERSIONS:
        problems.append("timestamp v%d is unavailable" % versions["timestamp"])
    root_blob = _git(repo, "rev-parse", "--verify", "%s:%s" % (head, SIGNED % "root"))
    if (not root_blob or state["bound"]["root"] != root_blob.decode().strip()
            or source["versions"]["root"] != state["signed"]["root"]["version"]):
        problems.append("root changed: outside same-targets renewal scope")
    if "targets" in staged or versions["targets"] != RENEWAL_TARGETS_VERSION:
        problems.append("targets changed: outside same-targets renewal of generation 8")
    for role, highest in highest_signed.items():
        if state["signed"][role]["version"] < highest:
            problems.append("checked-in %s version rolled back from %d" % (role, highest))
    if staged:
        for key, blob in state["bound"].items():
            if not blob:
                problems.append("missing staged binding for %s" % key)
    status = source.get("activation_status")
    if dispatch and (status != "staged_candidate" or staged != {"snapshot", "timestamp"}):
        problems.append("dispatch requires a staged_candidate source staging snapshot and timestamp")
    if status == "active":
        problems += _import_problems(state)
    return problems


def check_catalog_reservations(repo, head="HEAD", *, dispatch=True):
    problems = reservation_problems(repo, head, dispatch=dispatch)
    if problems:
        raise SystemExit("Runtime catalog reservation check failed:\n- " + "\n- ".join(problems))


def preflight_dispatch(repo):
    """Check the committed signing inputs before either signing environment is entered."""
    check_catalog_reservations(repo)
    paths = [SOURCE, *BOUND.values(), *(SIGNED % role for role in ("root", *ROLES))]
    for path in paths:
        if (repo / path).read_bytes() != _git(repo, "cat-file", "blob", "HEAD:" + path):
            raise SystemExit("Catalog input differs from HEAD: " + path)
    return CATALOG.preflight_renewal(repo / SOURCE, repo / "runtime/catalog/signed", int(time.time()))


if __name__ == "__main__":
    print(json.dumps(preflight_dispatch(Path(__file__).resolve().parents[1]), sort_keys=True))
