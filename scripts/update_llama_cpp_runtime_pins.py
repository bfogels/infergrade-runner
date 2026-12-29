#!/usr/bin/env python3
"""Move the managed llama.cpp runtimes to a newer official release.

Rewrites ``runtime/llama_cpp_native_releases.json`` from GitHub's published
asset digests. The current builds stay in the manifest as ``previous_release``
so every new build has an installable rollback. Anything older is dropped,
except builds the signed runtime catalog needs installed as its own rollback.

A platform upstream no longer builds stops the script. Pass the last release
that still had it as ``--last-release-for-dropped``; that platform then stays
on that build, and the manifest says so.

This only changes pins. It does not test, promote or publish anything: follow
``docs/contributing/runtime-updates.md`` for the checks that must pass first.
"""

import argparse
import copy
import difflib
import json
import pathlib
import re
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime" / "llama_cpp_native_releases.json"
CATALOG = ROOT / "runtime" / "catalog" / "catalog-source.json"
UPSTREAM = "https://github.com/ggml-org/llama.cpp/releases/download/"
DROPPED_NOTE = (
    "Upstream no longer publishes this platform; this is the last release that did. "
    "Models that need a newer llama.cpp will not open here."
)


def _asset(assets: Dict[str, Dict[str, Any]], url: str) -> Dict[str, Any]:
    name = url.rsplit("/", 1)[1]
    asset = assets.get(name)
    if asset is None:
        raise ValueError(f"upstream release has no asset named {name}")
    if asset.get("browser_download_url") != url:
        raise ValueError(f"{name}: unexpected download URL")
    digest = str(asset.get("digest") or "")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest) or int(asset.get("size") or 0) <= 0:
        raise ValueError(f"{name}: upstream published no usable digest or size")
    return {"url": url, "sha256": digest[7:], "size_bytes": int(asset["size"])}


def _renamed(value: str, old: str, new: str) -> str:
    if old not in value:
        raise ValueError(f"expected {old} in {value!r}")
    return value.replace(old, new)


def _identity(release: Dict[str, Any]) -> Tuple[str, str, Dict[str, Dict[str, Any]]]:
    tag = str(release.get("tag_name") or "")
    semantic = str((release.get("semantic_release") or {}).get("tag") or "")
    if not re.fullmatch(r"b[0-9]+", tag) or not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", semantic):
        raise ValueError("release must be resolved by resolve_llama_cpp_release.py from a vX.Y.Z tag")
    return tag, semantic, {item["name"]: item for item in release.get("assets", [])}


def advance(
    manifest: Dict[str, Any],
    release: Dict[str, Any],
    portable: Optional[Dict[str, Any]] = None,
    last_for_dropped: Optional[Dict[str, Any]] = None,
    keep: FrozenSet[str] = frozenset(),
) -> Dict[str, Any]:
    """Return the manifest with ``release`` as the default and the old default as rollback.

    ``keep`` names older builds that must stay installable.
    """
    newest = _identity(release)
    if int(newest[0][1:]) <= int(manifest["binary_release"][1:]):
        raise ValueError(f"{newest[0]} is not newer than the current pin {manifest['binary_release']}")
    current = [row for row in manifest["runtimes"] if row["channel"] != "previous_release"]
    fresh: List[Dict[str, Any]] = []
    superseded: List[Dict[str, Any]] = []
    for row in current:
        origin = row.get("build_origin")
        if origin and "-glibc228-" not in row["runtime_id"]:
            superseded.append(row)  # The portable build runs on the same hosts.
            continue
        old_tag, old_semantic = row["upstream"]["tag"], row["upstream"]["semantic_version"]
        entry = copy.deepcopy(row)
        entry["compatibility_notes"] = [note for note in row["compatibility_notes"] if note != DROPPED_NOTE]
        tag, semantic, assets = newest
        if not origin and _renamed(row["archive"]["url"], old_tag, tag).rsplit("/", 1)[1] not in assets:
            if last_for_dropped is None:
                wanted = _renamed(row["archive"]["url"], old_tag, tag).rsplit("/", 1)[1]
                similar = difflib.get_close_matches(wanted, assets, n=3) or ["none"]
                raise ValueError(
                    f"{semantic} has no {wanted} for {row['runtime_id']}. Similar assets: {', '.join(similar)}. "
                    "If upstream renamed it, update the archive URL in the manifest. Only if upstream "
                    "stopped building this platform, pass --last-release-for-dropped."
                )
            tag, semantic, assets = _identity(last_for_dropped)
            entry["compatibility_notes"].append(DROPPED_NOTE)
            if tag == old_tag:
                # Already on the last build upstream published; keep its rollback too.
                fresh.append(entry)
                superseded.extend(
                    other for other in manifest["runtimes"]
                    if other["runtime_id"] == row["rollback_runtime_id"] and other is not row
                )
                continue
        entry["runtime_id"] = _renamed(row["runtime_id"], old_tag, tag)
        entry["version_label"] = _renamed(row["version_label"], old_semantic, semantic)
        entry["rollback_runtime_id"] = row["runtime_id"]
        entry["upstream"].update(
            tag=tag,
            semantic_version=semantic,
            release_url=f"https://github.com/ggml-org/llama.cpp/releases/tag/{semantic}",
        )
        if origin:
            if portable is None:
                raise ValueError("the portable Linux builds need --portable-release")
            name = _renamed(row["archive"]["url"].rsplit("/", 1)[1], old_tag, tag)
            archive = portable["assets"].get(name)
            if archive is None:
                raise ValueError(f"portable release has no asset named {name}")
            entry["archive"].update(archive)
            entry["build_origin"].update(portable["build_origin"])
        else:
            if not row["archive"]["url"].startswith(UPSTREAM):
                raise ValueError(f"{row['runtime_id']}: archive is not an upstream asset")
            entry["archive"].update(_asset(assets, _renamed(row["archive"]["url"], old_tag, tag)))
            for dependency in entry["dependencies"]:
                dependency.update(_asset(assets, _renamed(dependency["url"], old_tag, tag)))
            # Qualification belongs to the exact build it was measured on.
            entry["channel"] = "upstream_release"
        fresh.append(entry)
        superseded.append(row)
    covered = {row["runtime_id"] for row in fresh + superseded}
    superseded.extend(
        row for row in manifest["runtimes"] if row["runtime_id"] in keep and row["runtime_id"] not in covered
    )
    missing = keep - covered - {row["runtime_id"] for row in superseded}
    if missing:
        raise ValueError("the signed catalog rolls back to builds the manifest lacks: " + ", ".join(sorted(missing)))
    previous = copy.deepcopy(superseded)
    for row in previous:
        row["channel"] = "previous_release"
        row["rollback_runtime_id"] = row["runtime_id"]
    return {"release": newest[1], "binary_release": newest[0], "runtimes": fresh + previous}


def catalog_rollbacks(path: pathlib.Path = CATALOG) -> FrozenSet[str]:
    """Managed builds a signed-catalog runtime must be able to roll back to."""
    targets = [row["custom"] for row in json.loads(path.read_text(encoding="utf-8"))["targets"].values()]
    return frozenset(row["rollback_runtime_id"] for row in targets) - {row["runtime_id"] for row in targets}


def load_portable(path: pathlib.Path) -> Dict[str, Any]:
    """Read ``gh release view --json tagName,assets,body`` output plus the build provenance."""
    value = json.loads(path.read_text(encoding="utf-8"))
    assets = {}
    for item in value["assets"]:
        digest = str(item.get("digest") or "")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"{item.get('name')}: GitHub reported no SHA-256 digest")
        assets[item["name"]] = {"url": item["url"], "sha256": digest[7:], "size_bytes": int(item["size"])}
    origin = value["build_origin"]
    for key in ("upstream_commit", "source_archive_sha256", "build_workflow"):
        if not origin.get(key):
            raise ValueError(f"portable build_origin is missing {key}")
    return {"assets": assets, "build_origin": origin}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--release-json", type=pathlib.Path, required=True,
                        help="output of resolve_llama_cpp_release.py for a vX.Y.Z release")
    parser.add_argument("--portable-release", type=pathlib.Path,
                        help="gh release view JSON for InferGrade's portable Linux builds, with build_origin added")
    parser.add_argument("--last-release-for-dropped", type=pathlib.Path,
                        help="resolved release JSON for platforms the new release no longer builds")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    release = json.loads(args.release_json.read_text(encoding="utf-8"))
    portable = load_portable(args.portable_release) if args.portable_release else None
    dropped = args.last_release_for_dropped
    last = json.loads(dropped.read_text(encoding="utf-8")) if dropped else None
    updated = advance(manifest, release, portable, last, catalog_rollbacks())
    args.manifest.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    print(f"{manifest['release']} ({manifest['binary_release']}) -> {updated['release']} ({updated['binary_release']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
