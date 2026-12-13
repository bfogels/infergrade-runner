"""Resolve and verify the catalog-pinned managed llama.cpp build for ``infergrade bench``.

EXPERIMENTAL. The bench must name exactly which runtime produced its numbers
and must never run an unverified binary. This module reads the active staged
runtime catalog in the Runner runtime cache, picks the upstream llama.cpp
target for this platform, finds that installed managed build, and re-verifies
it with the Runner's existing package check (``runtime_locks._package_root``)
plus a size and sha256 check of every file the build registry lists.

It never downloads, installs or selects anything, never searches ``PATH``,
and does not change the user's selected runtime. When the pinned build or its
benchmark tool is missing or fails verification it raises
``PinnedRuntimeError``; callers report that and measure nothing.

What is and is not verified here:

* ``targets.json`` bytes must match the digest recorded in ``active.json``
  (the same check ``runtime_locks`` applies). The catalog signatures are
  verified by the native installer when it stages a generation; this Python
  path does not re-verify them and says so in the returned identity.
* The installed build must pass ``runtime_locks._package_root`` (registry and
  source-assertion identity) and every registry file must match on size and
  sha256 before the benchmark tool is used.
"""

import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Any, Dict, Optional

from infergrade import runtime_locks
from infergrade.runtimes import llama_cpp_runtime_dir, selected_llama_cpp_runtime

BENCH_TOOL = "llama-batched-bench"
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_MATURITY_RANK = {"stable": 3, "reviewed": 2, "reviewed_candidate": 1, "candidate": 0}
_MAX_REGISTRY_FILES = 4096


class PinnedRuntimeError(RuntimeError):
    """The pinned runtime cannot be resolved or verified; nothing was run."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _platform_keys() -> Dict[str, Any]:
    system = platform.system().lower()
    if system == "darwin":
        system = "macos"
    arch = (runtime_locks._normalized_platform_arch() or "").lower()
    arches = {arch}
    if arch in ("aarch64", "arm64"):
        arches.update({"aarch64", "arm64"})
    return {"system": system, "arches": arches}


def read_active_catalog(root: Optional[Path] = None) -> Dict[str, Any]:
    """Return the active staged catalog generation after the digest check."""
    root = Path(root) if root is not None else llama_cpp_runtime_dir()
    catalog_root = root / "catalog"
    try:
        active = json.loads((catalog_root / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PinnedRuntimeError(
            "No active runtime catalog is staged in the Runner runtime cache. "
            "Set up the managed llama.cpp runtime first; bench does not download or install anything."
        ) from exc
    generation = str(active.get("generation") or "") if isinstance(active, dict) else ""
    if not generation or "/" in generation or "\\" in generation or ".." in generation:
        raise PinnedRuntimeError("The active runtime catalog names an invalid generation.")
    targets_path = catalog_root / "generations" / generation / "targets.json"
    try:
        targets_bytes = targets_path.read_bytes()
    except OSError as exc:
        raise PinnedRuntimeError("The active runtime catalog generation is missing its targets.") from exc
    targets_sha256 = hashlib.sha256(targets_bytes).hexdigest()
    if targets_sha256 != active.get("targets_sha256"):
        raise PinnedRuntimeError("The active runtime catalog targets do not match their recorded digest.")
    try:
        envelope = json.loads(targets_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PinnedRuntimeError("The active runtime catalog targets are not valid JSON.") from exc
    signed = envelope.get("signed") if isinstance(envelope, dict) else None
    if not isinstance(signed, dict) or not isinstance(signed.get("targets"), dict):
        raise PinnedRuntimeError("The active runtime catalog has no signed targets.")
    return {
        "generation": generation,
        "targets_sha256": targets_sha256,
        "targets_version": signed.get("version"),
        "targets": signed["targets"],
    }


def select_catalog_llama_cpp_target(catalog: Dict[str, Any], keys: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pick the highest-maturity, unrevoked upstream llama.cpp target for this host."""
    keys = keys or _platform_keys()
    candidates = []
    for name, target in sorted((catalog.get("targets") or {}).items()):
        custom = dict((target or {}).get("custom") or {})
        if custom.get("runtime_family") != "llama.cpp":
            continue  # forks are never the bench default
        if custom.get("revoked") is True or custom.get("maturity") == "revoked":
            continue
        if str(custom.get("system") or "").lower() != keys["system"]:
            continue
        if str(custom.get("arch") or "").lower() not in keys["arches"]:
            continue
        if not _SHA256.fullmatch(str(custom.get("runtime_build_id") or "")):
            continue
        rank = _MATURITY_RANK.get(str(custom.get("maturity") or ""), 0)
        candidates.append((rank, name, custom))
    if not candidates:
        raise PinnedRuntimeError(
            "The active runtime catalog has no llama.cpp target for %s/%s." % (keys["system"], sorted(keys["arches"])[0])
        )
    _rank, name, custom = max(candidates, key=lambda item: (item[0], item[1]))
    upstream = custom.get("upstream") if isinstance(custom.get("upstream"), dict) else {}
    return {
        "target_name": name,
        "runtime_id": custom.get("runtime_id"),
        "runtime_build_id": custom["runtime_build_id"],
        "maturity": custom.get("maturity"),
        "upstream_release": upstream.get("release") or upstream.get("tag"),
        "rollback_runtime_build_id": custom.get("rollback_runtime_build_id"),
    }


def _selected_record() -> Dict[str, Any]:
    selected = selected_llama_cpp_runtime()
    build = selected.get("runtime_build") if isinstance(selected, dict) else None
    identifier = build.get("runtime_build_id") if isinstance(build, dict) else None
    if not isinstance(identifier, str) or not _SHA256.fullmatch(identifier):
        return {}
    return selected


def _installed_record(root: Path, build_id: str) -> Dict[str, Any]:
    selected = _selected_record()
    if selected and selected["runtime_build"]["runtime_build_id"] == build_id:
        return selected
    history = root / "selection-history" / (build_id + ".json")
    try:
        record = json.loads(history.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PinnedRuntimeError(
            "Managed runtime build %s is not installed in the Runner runtime cache; bench does not download it."
            % build_id[:12]
        ) from exc
    if not isinstance(record, dict) or str(((record.get("runtime_build") or {}).get("runtime_build_id")) or "") != build_id:
        raise PinnedRuntimeError("The installed runtime record does not match build %s." % build_id[:12])
    return record


def _registry_files(root: Path, build_id: str) -> list:
    try:
        registry = json.loads((root / "build-metadata" / (build_id + ".json")).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PinnedRuntimeError("The managed runtime registry for build %s is unreadable." % build_id[:12]) from exc
    files = list(((registry.get("identity") or {}).get("files")) or []) if isinstance(registry, dict) else []
    if not files or len(files) > _MAX_REGISTRY_FILES:
        raise PinnedRuntimeError("The managed runtime registry has an unusable file list.")
    return files


def _verify_registry_files(files: list, package_root: Path) -> int:
    canonical_root = package_root.resolve()
    for item in files:
        relative = str(item.get("relative_path") or "")
        if not relative or relative.startswith("/") or ".." in Path(relative).parts:
            raise PinnedRuntimeError("The managed runtime registry lists an unsafe path.")
        # As in runtime_locks._package_records: in-package symlinks are content
        # aliases; anything resolving outside the immutable root is refused.
        path = (package_root / relative).resolve()
        if canonical_root not in path.parents or not path.is_file():
            raise PinnedRuntimeError("Managed runtime file is missing or outside its package: %s" % relative)
        if int(path.stat().st_size) != int(item.get("size_bytes") or -1) or _sha256_file(path) != item.get("sha256"):
            raise PinnedRuntimeError(
                "Managed runtime file changed since installation: %s. Reinstall the runtime; bench will not run it." % relative
            )
    return len(files)


def _release_label(record: Dict[str, Any], target: Dict[str, Any], build_id: str) -> Optional[str]:
    upstream = record.get("upstream") if isinstance(record.get("upstream"), dict) else {}
    label = upstream.get("release") or upstream.get("tag")
    # Rollbacks and explicit builds need not match the active catalog target.
    pinned = target.get("upstream_release") if build_id == target["runtime_build_id"] else None
    if pinned and label and str(label) != str(pinned):
        raise PinnedRuntimeError("The installed release label conflicts with the active catalog for this build.")
    return str(label or pinned) if label or pinned else None


def resolve_managed_bench_binary(
    runtime_build_id: Optional[str] = None,
    root: Optional[Path] = None,
    binary_name: str = BENCH_TOOL,
) -> Dict[str, Any]:
    """Return a verified benchmark tool path plus a path-free runtime identity.

    With no ``runtime_build_id`` the active catalog's llama.cpp target is used
    (``selection_basis = active_signed_catalog``). An explicit build id must be
    an installed, verifiable managed build; it is labelled as the catalog pin,
    the catalog rollback, or an explicit unpinned managed build. There is no
    fallback: any failure raises ``PinnedRuntimeError``.
    """
    if binary_name != BENCH_TOOL:
        raise PinnedRuntimeError("Unsupported bench tool: %s" % binary_name)
    root = Path(root) if root is not None else llama_cpp_runtime_dir()
    catalog = read_active_catalog(root)
    target = select_catalog_llama_cpp_target(catalog)
    if runtime_build_id is None:
        build_id = target["runtime_build_id"]
        basis = "active_signed_catalog"
    else:
        build_id = str(runtime_build_id).strip().lower()
        if not _SHA256.fullmatch(build_id):
            raise PinnedRuntimeError("--runtime-build-id must be a 64-character lowercase sha256 build id.")
        if build_id == target["runtime_build_id"]:
            basis = "active_signed_catalog"
        elif build_id == target.get("rollback_runtime_build_id"):
            basis = "catalog_rollback"
        else:
            basis = "explicit_managed_build_unpinned"
    record = _installed_record(root, build_id)
    binaries = record.get("binaries") if isinstance(record.get("binaries"), dict) else {}
    paths = {role: Path(str(path)).resolve() for role, path in binaries.items() if path}
    if "cli" not in paths:
        raise PinnedRuntimeError("The installed runtime record has no llama-cli binary.")
    archive = record.get("archive") if isinstance(record.get("archive"), dict) else {}
    metadata = {
        "origin": "managed_download",
        "managed_runtime_build": record.get("runtime_build") if isinstance(record.get("runtime_build"), dict) else {},
        "archive_sha256": archive.get("sha256"),
        "archive_checksum_verified": bool(archive.get("checksum_verified")),
    }
    try:
        package_root = runtime_locks._package_root(paths, metadata)
    except RuntimeError as exc:
        raise PinnedRuntimeError(str(exc)) from exc
    if package_root is None:
        raise PinnedRuntimeError(
            "Managed runtime build %s failed Runner package verification (%s)." % (build_id[:12], metadata.get("origin"))
        )
    files = _registry_files(root, build_id)
    verified_files = _verify_registry_files(files, package_root)
    binary = paths["cli"].parent / binary_name
    try:
        relative = binary.resolve().relative_to(package_root.resolve()).as_posix()
    except ValueError:
        relative = None
    entry = next((item for item in files if relative and item.get("relative_path") == relative), None)
    if entry is None or not binary.is_file():
        raise PinnedRuntimeError(
            "Managed runtime build %s does not include %s. Bench will not use any other binary."
            % (build_id[:12], binary_name)
        )
    selected = _selected_record()
    selected_build = selected["runtime_build"]["runtime_build_id"] if selected else None
    identity = {
        "runtime_family": "llama.cpp",
        "runtime_id": metadata.get("runtime_id") or record.get("runtime_id"),
        "runtime_build_id": build_id,
        "build": _release_label(record, target, build_id),
        "selection_basis": basis,
        "pinned": basis == "active_signed_catalog",
        "maturity": metadata.get("channel"),
        "catalog": {
            "generation": catalog["generation"],
            "targets_sha256": catalog["targets_sha256"],
            "targets_version": catalog.get("targets_version"),
            "target_name": target["target_name"],
            "target_runtime_build_id": target["runtime_build_id"],
            "signature_check": "verified by the native installer when staged; not re-verified by this Python path",
            "targets_digest_check": "targets.json sha256 matches active.json",
        },
        "package_verification": "runtime_locks._package_root passed; %d registry files matched size and sha256" % verified_files,
        "bench_tool": {"name": binary_name, "sha256": entry.get("sha256"), "size_bytes": entry.get("size_bytes")},
        "selected_runtime_build_id": selected_build,
        "differs_from_selected_runtime": selected_build != build_id if selected_build else None,
        "selected_runtime_id": selected.get("runtime_id") if selected else None,
    }
    return {"binary_path": str(binary), "identity": identity}
