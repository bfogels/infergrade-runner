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
  (the same check ``runtime_locks`` applies).
* Catalog expiry is disclosed, never enforced: an installed, verified build
  stays usable offline. Expiry is read only from role files bound to what the
  native installer staged (``metadata_sha256``, or the generation name for
  older pointers) and judged against this machine's clock. It describes
  whether *new* catalog installs can proceed, not the installed build. The catalog signatures are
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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from infergrade import runtime_locks
from infergrade.runtimes import llama_cpp_runtime_dir, selected_llama_cpp_runtime

BENCH_TOOL = "llama-batched-bench"
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_NUMBERED_RELEASE = re.compile(r"b[0-9]{1,10}")
_CLI_NAMES = ("llama-cli", "llama-cli.exe")  # names the native writer installs
_MATURITY_RANK = {"stable": 3, "reviewed": 2, "reviewed_candidate": 1, "candidate": 0}
_MAX_REGISTRY_FILES = 4096
_CATALOG_ROLES = ("root", "timestamp", "snapshot", "targets")
# Same per-role size bounds as the native loader (runtime_catalog.rs, load_active_runtime_catalog).
_CATALOG_ROLE_MAX_BYTES = {"root": 256 * 1024, "timestamp": 256 * 1024, "snapshot": 512 * 1024}
EXPIRY_BASIS = "role files matching staged digests; this machine's clock; signatures not re-verified here"


class PinnedRuntimeError(RuntimeError):
    """The pinned runtime cannot be resolved or verified; nothing was run.

    ``kind`` classifies the failure for user guidance (see ``recovery_guidance``):
    catalog_missing, catalog_invalid, platform_unsupported, build_missing,
    build_unverified, build_changed, tool_missing or invalid_request.
    """

    def __init__(self, message: str, kind: str = "build_unverified", target: Optional[str] = None,
                 build_id: Optional[str] = None):
        super().__init__(message)
        self.kind = kind
        self.target = target
        self.build_id = build_id
        # For a missing catalog pin: the rollback build a catalog install requires (runner-engine
        # ensure_rollback_selection) and whether it is recorded as installed here (None = unknown).
        self.rollback_build_id: Optional[str] = None
        self.rollback_present: Optional[bool] = None
        # Full id of the already selected managed build, only when it verified as a bench candidate.
        self.selected_alternative: Optional[str] = None
        # Disclosure of the staged catalog's expiry (see catalog_expiry); None when not established.
        self.catalog_expiry: Optional[Dict[str, Any]] = None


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


def _bounded_role_bytes(path: Path, limit: int) -> Optional[bytes]:
    try:
        size = path.stat().st_size
        if size <= 0 or size > limit:
            return None
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
        return data if len(data) == size else None
    except OSError:
        return None


def _role_expiry(data: Optional[bytes]) -> Optional[int]:
    try:
        value = json.loads(data.decode("utf-8"))["signed"]["expires_unix"]
    except (AttributeError, UnicodeDecodeError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return value if type(value) is int and 0 < value < 2**64 else None


def catalog_expiry(generation_dir: Path, active: Dict[str, Any], targets_bytes: bytes,
                   now: Optional[int] = None) -> Dict[str, Any]:
    """Disclose whether the staged catalog generation has expired. Never raises; never a refusal.

    A role counts only when its bytes match a binding the native installer recorded: the per-role
    ``metadata_sha256`` in ``active.json``, or, for an older pointer without it, the generation name
    ``<timestamp version>-<first 16 hex of sha256(root|timestamp|snapshot|targets)>``. ``targets`` is
    always bound by the mandatory ``targets_sha256`` check. State: ``expired`` when any bound role
    expires at or before now (the native boundary), ``not_expired`` when all four are bound and later,
    otherwise ``unknown``.
    """
    now = int(time.time()) if now is None else int(now)
    raw = {role: _bounded_role_bytes(generation_dir / (role + ".json"), limit)
           for role, limit in _CATALOG_ROLE_MAX_BYTES.items()}
    raw["targets"] = targets_bytes
    bound = {"targets"}
    hashes = active.get("metadata_sha256")
    if isinstance(hashes, dict):
        bound.update(role for role in ("root", "timestamp", "snapshot")
                     if raw[role] is not None and hashes.get(role) == hashlib.sha256(raw[role]).hexdigest())
    elif "metadata_sha256" not in active and None not in raw.values():
        try:
            version = json.loads(raw["timestamp"].decode("utf-8"))["signed"]["version"]
        except (UnicodeDecodeError, ValueError, KeyError, TypeError, RecursionError):
            version = None
        if type(version) is int and 0 < version < 2**64:
            digest = hashlib.sha256(b"".join(raw[role] for role in _CATALOG_ROLES)).hexdigest()
            if active.get("generation") == "%d-%s" % (version, digest[:16]):
                bound.update(_CATALOG_ROLES)
    expiries = {role: _role_expiry(raw[role]) for role in sorted(bound)}
    known = {role: value for role, value in expiries.items() if value is not None}
    unbound = sorted(role for role in _CATALOG_ROLES if role not in known)
    if any(value <= now for value in known.values()):
        state = "expired"
    elif not unbound:
        state = "not_expired"
    else:
        state = "unknown"
    earliest = min(known.values()) if known else None
    return {
        "state": state,
        "earliest_expires_unix": earliest,
        "earliest_expires_utc": _utc(earliest),
        "unbound_roles": unbound,
        "new_catalog_installs": {
            "expired": "requires a renewed catalog on this machine",
            "unknown": "decided by the native installer, which refuses an expired catalog",
            "not_expired": "decided by the native installer; the catalog was unexpired when bench checked",
        }[state],
        "basis": EXPIRY_BASIS,
    }


def _utc(value: Optional[int]) -> Optional[str]:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(value, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (OverflowError, OSError, ValueError):
        return None


def read_active_catalog(root: Optional[Path] = None) -> Dict[str, Any]:
    """Return the active staged catalog generation after the digest check."""
    root = Path(root) if root is not None else llama_cpp_runtime_dir()
    catalog_root = root / "catalog"
    try:
        active = json.loads((catalog_root / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PinnedRuntimeError(
            "No active runtime catalog is staged in the Runner runtime cache. "
            "Bench does not download or install anything.",
            kind="catalog_missing",
        ) from exc
    generation = str(active.get("generation") or "") if isinstance(active, dict) else ""
    if not generation or "/" in generation or "\\" in generation or ".." in generation:
        raise PinnedRuntimeError("The active runtime catalog names an invalid generation.", kind="catalog_invalid")
    targets_path = catalog_root / "generations" / generation / "targets.json"
    try:
        targets_bytes = targets_path.read_bytes()
    except OSError as exc:
        raise PinnedRuntimeError("The active runtime catalog generation is missing its targets.",
                                 kind="catalog_invalid") from exc
    targets_sha256 = hashlib.sha256(targets_bytes).hexdigest()
    if targets_sha256 != active.get("targets_sha256"):
        raise PinnedRuntimeError("The active runtime catalog targets do not match their recorded digest.",
                                 kind="catalog_invalid")
    try:
        envelope = json.loads(targets_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PinnedRuntimeError("The active runtime catalog targets are not valid JSON.", kind="catalog_invalid") from exc
    signed = envelope.get("signed") if isinstance(envelope, dict) else None
    if not isinstance(signed, dict) or not isinstance(signed.get("targets"), dict):
        raise PinnedRuntimeError("The active runtime catalog has no signed targets.", kind="catalog_invalid")
    return {
        "generation": generation,
        "targets_sha256": targets_sha256,
        "targets_version": signed.get("version"),
        "targets": signed["targets"],
        "expiry": catalog_expiry(catalog_root / "generations" / generation, active, targets_bytes),
    }


def select_catalog_llama_cpp_target(catalog: Dict[str, Any], keys: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pick the highest-maturity, unrevoked upstream llama.cpp target for this host."""
    keys = keys or _platform_keys()
    candidates = []
    for name, target in sorted((catalog.get("targets") or {}).items()):
        if not isinstance(target, dict) or not isinstance(target.get("custom", {}), dict):
            raise PinnedRuntimeError("The active runtime catalog contains a malformed target.", kind="catalog_invalid")
        custom = target.get("custom", {})
        if custom.get("runtime_family") != "llama.cpp":
            continue  # forks are never the bench default
        if custom.get("revoked") is True or custom.get("maturity") == "revoked":
            continue
        if str(custom.get("system") or "").lower() != keys["system"]:
            continue
        if str(custom.get("arch") or "").lower() not in keys["arches"]:
            continue
        identifier = custom.get("runtime_build_id")
        if not isinstance(identifier, str) or not _SHA256.fullmatch(identifier):
            continue
        rank = _MATURITY_RANK.get(str(custom.get("maturity") or ""), 0)
        candidates.append((rank, name, custom))
    if not candidates:
        raise PinnedRuntimeError(
            "The active runtime catalog has no llama.cpp target for %s/%s." % (keys["system"], sorted(keys["arches"])[0]),
            kind="platform_unsupported",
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
        text = history.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PinnedRuntimeError(
            "Managed runtime build %s is not installed in the Runner runtime cache; bench does not download it."
            % build_id[:12],
            kind="build_missing", build_id=build_id,
        ) from exc
    except (OSError, ValueError) as exc:
        # Present but unreadable is not "missing": no install or alternative-build advice (as the native rollback
        # reader, which reports an invalid history record separately from an absent one).
        raise PinnedRuntimeError("The installed runtime record for build %s is unreadable." % build_id[:12]) from exc
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise PinnedRuntimeError("The installed runtime record for build %s is not valid JSON." % build_id[:12]) from exc
    build = record.get("runtime_build") if isinstance(record, dict) else None
    if not isinstance(build, dict) or build.get("runtime_build_id") != build_id:
        raise PinnedRuntimeError("The installed runtime record does not match build %s." % build_id[:12])
    return record


_ROLLBACK_REQUIRED_ROLES = ("cli", "server")


def _rollback_recorded(root: Path, build_id: str) -> bool:
    """Whether the rollback is a complete, verifiable managed package in this cache.

    Requires a matching managed record, the Runner's package identity check (exact registry-backed root,
    source assertion, verified archive checksum), every registry file intact, and the CLI and server
    binaries listed in that exact package. The benchmark tool is not required of a rollback. The native
    installer still makes the final check; a stale directory or partial record is not a usable rollback.
    """
    try:
        record = _installed_record(root, build_id)
    except (PinnedRuntimeError, OSError):
        return False
    if not isinstance(record, dict) or record.get("source") != "managed_download":
        return False
    binaries = record.get("binaries") if isinstance(record.get("binaries"), dict) else {}
    paths = {}
    for role in _ROLLBACK_REQUIRED_ROLES:
        value = binaries.get(role)
        if not isinstance(value, str) or not value.strip():
            return False
        try:
            paths[role] = Path(value).resolve()
        except (ValueError, OSError, RuntimeError):
            return False
    archive = record.get("archive") if isinstance(record.get("archive"), dict) else {}
    metadata = {
        "origin": "managed_download",
        "managed_runtime_build": record.get("runtime_build") if isinstance(record.get("runtime_build"), dict) else {},
        "archive_sha256": archive.get("sha256"),
        "archive_checksum_verified": archive.get("checksum_verified") is True,
    }
    try:
        package_root = runtime_locks._package_root(paths, metadata)
        if package_root is None:
            return False
        package_root = Path(package_root).resolve()
        if package_root != (root / "builds" / build_id).resolve():
            return False
        files = _registry_files(root, build_id)
        _verify_registry_files(files, package_root)
    except (RuntimeError, OSError, ValueError, TypeError, AttributeError, OverflowError):
        return False
    listed = {str(item.get("relative_path")) for item in files if isinstance(item, dict)}
    for path in paths.values():
        try:
            relative = path.relative_to(package_root).as_posix()
        except ValueError:
            return False
        if relative not in listed or not path.is_file():
            return False
    return True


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
                "Managed runtime file changed since installation: %s. Bench will not run this build." % relative,
                kind="build_changed",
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


# Commands and labels below were checked against this Runner revision: the native CLI help in
# apps/runner-cli/src/main.rs, the Desktop views in apps/desktop-runner/src/desktopViews.js, and the
# catalog installer in crates/runner-engine/src/lib.rs (install_runtime_catalog_target requires an
# installed rollback build; catalog and managed installs both change the selected runtime).
_REFRESH = ("Refresh the signed runtime catalog by opening Advanced in Desktop or running "
            "`infergrade-runner runtime catalog-refresh`. If refresh reports expired metadata, wait for a renewed "
            "catalog. Run bench again after refresh succeeds.")
_SUPPORT = "Use `infergrade-runner support summary` to prepare a summary for support."
_STATUS = "Check the current selection with `infergrade-runner runtime status`."
_SAFE_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/+-]{0,200}")


def _selected_alternative_hint(error: PinnedRuntimeError) -> list:
    alternative = getattr(error, "selected_alternative", None)
    if not isinstance(alternative, str) or not _SHA256.fullmatch(alternative) or alternative == error.build_id:
        return []
    return [
        "Optional: your currently selected managed runtime is a different installed build that passed package "
        "verification here. To measure it instead, without changing any selection, run bench again with "
        "`--runtime-build-id %s`." % alternative,
        "That is not the catalog pin. Its numbers apply only to this machine and that exact build, and bench still "
        "refuses the result unless the version and workload checks pass.",
    ]


def _missing_pin_guidance(error: PinnedRuntimeError) -> list:
    return _missing_pin_steps(error) + _selected_alternative_hint(error)


_INSTALLER_DECIDES = ("Bench could not confirm the staged catalog's expiry here. The native installer makes the "
                      "final check and refuses an expired catalog.")


def _missing_pin_steps(error: PinnedRuntimeError) -> list:
    target = error.target or ""
    build_id = error.build_id or ""
    lines = ["The catalog pins build %s." % build_id[:12]]
    expiry = error.catalog_expiry if isinstance(error.catalog_expiry, dict) else {}
    if expiry.get("state") == "expired":
        when = expiry.get("earliest_expires_utc") or "an earlier date"
        return lines + [
            "The staged signed catalog expired on %s by this machine's clock, so it cannot install the pinned "
            "build until you refresh to a renewed catalog." % when,
            _REFRESH,
        ]
    if expiry.get("state") != "not_expired":
        lines.append(_INSTALLER_DECIDES)
    if not error.rollback_build_id:
        return lines + ["Bench could not identify the required rollback build.", _REFRESH]
    if not error.rollback_present:
        return lines + [
            "Bench could not confirm the required rollback build %s in this cache." % error.rollback_build_id,
            "Catalog installation requires this full build ID. A matching release name alone is insufficient.",
            _STATUS,
        ]
    lines.extend([
        "Bench verified the installed managed package for rollback build %s (record, files, CLI and server)."
        % error.rollback_build_id[:12],
        "Installing a build changes the selected runtime for other Runner work. " + _STATUS,
        "To install the pinned build in Desktop, open Advanced, choose the Reviewed build and click Install selected build.",
    ])
    if isinstance(target, str) and _SAFE_TARGET.fullmatch(target) and ".." not in target and _SHA256.fullmatch(build_id):
        lines.append("Or run `infergrade-runner runtime catalog-use --target %s --consent-build %s`."
                     % (target, build_id))
    return lines


def recovery_guidance(error: PinnedRuntimeError) -> list:
    """Path-free next steps for a bench runtime failure. Bench itself never installs or downloads."""
    kind = getattr(error, "kind", "build_unverified")
    if kind == "catalog_missing":
        return ["Bench needs the signed runtime catalog and the build it pins for this machine.", _REFRESH]
    if kind == "catalog_invalid":
        return [_REFRESH]
    if kind == "build_missing":
        if getattr(error, "target", None) and getattr(error, "build_id", None):
            return _missing_pin_guidance(error)
        return ["Bench needs the exact build you requested. Omit --runtime-build-id to request the catalog pin.",
                _STATUS]
    if kind == "tool_missing":
        return ["This build lacks llama-batched-bench. Installing the same build again cannot add it.", _STATUS]
    if kind == "build_changed":
        return ["Installed builds are immutable, and a file in this one no longer matches its install record.",
                "This version has no verified command that repairs an installed build, so bench will not run it.",
                _SUPPORT]
    if kind == "platform_unsupported":
        return ["The staged signed catalog has no llama.cpp target for this machine, so bench cannot run here."]
    if kind == "invalid_request":
        return []
    return ["The installed build could not be verified, so bench will not run it.", _SUPPORT]


def _verify_bench_package(root: Path, build_id: str, record: Dict[str, Any], binary_name: str):
    """Runner package verification plus a registry-listed bench tool. Raises ``PinnedRuntimeError``."""
    binaries = record.get("binaries") if isinstance(record.get("binaries"), dict) else {}
    paths = {role: Path(str(path)).resolve() for role, path in binaries.items() if path}
    if "cli" not in paths:
        raise PinnedRuntimeError("The installed runtime record has no llama-cli binary.")
    archive = record.get("archive") if isinstance(record.get("archive"), dict) else {}
    metadata = {
        "origin": "managed_download",
        "managed_runtime_build": record.get("runtime_build") if isinstance(record.get("runtime_build"), dict) else {},
        "archive_sha256": archive.get("sha256"),
        # A receipt must record an actual boolean true; truthy strings or numbers are malformed.
        "archive_checksum_verified": archive.get("checksum_verified") is True,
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
            % (build_id[:12], binary_name),
            kind="tool_missing", build_id=build_id,
        )
    try:
        cli_relative = paths["cli"].relative_to(package_root.resolve()).as_posix()
    except ValueError:
        cli_relative = None
    cli_registered = bool(cli_relative) and paths["cli"].name in _CLI_NAMES and paths["cli"].is_file() and any(
        item.get("relative_path") == cli_relative for item in files)
    return binary, entry, verified_files, metadata, cli_registered


def _selected_alternative(root: Path, target: Dict[str, Any], catalog: Dict[str, Any],
                          binary_name: str = BENCH_TOOL) -> Optional[str]:
    """Full id of the already selected managed build when it is a verifiable bench candidate, else None.

    Read-only and process-free: the existing managed selection record (source and runtime id as the native
    writer records them), Runner package verification, registry file hashes, registry-listed CLI and bench
    tool and a numbered release label. No scanning, no other build, no second
    resolver pass. Any failure, or a selection or catalog that changes while checking, yields no hint.
    """
    try:
        selected = _selected_record()
        if not selected:
            return None
        build_id = selected["runtime_build"]["runtime_build_id"]
        if build_id == target["runtime_build_id"]:
            return None
        if selected.get("source") != "managed_download":
            return None
        _binary, _entry, _count, metadata, cli_registered = _verify_bench_package(root, build_id, selected,
                                                                                  binary_name)
        # As the native writer: the selection names the verified assertion's runtime and its registered CLI.
        runtime_id = metadata.get("runtime_id")
        if not cli_registered or not isinstance(runtime_id, str) or selected.get("runtime_id") != runtime_id:
            return None
        label = _release_label(selected, target, build_id)
        if not isinstance(label, str) or not _NUMBERED_RELEASE.fullmatch(label):
            return None
        again = read_active_catalog(root)
        if _selected_record() != selected or (again.get("generation"), again.get("targets_sha256")) != (
                catalog.get("generation"), catalog.get("targets_sha256")):
            return None
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None
    return build_id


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
        raise PinnedRuntimeError("Unsupported bench tool: %s" % binary_name, kind="invalid_request")
    root = Path(root) if root is not None else llama_cpp_runtime_dir()
    catalog = read_active_catalog(root)
    target = select_catalog_llama_cpp_target(catalog)
    if runtime_build_id is None:
        build_id = target["runtime_build_id"]
        basis = "active_signed_catalog"
    else:
        build_id = str(runtime_build_id).strip().lower()
        if not _SHA256.fullmatch(build_id):
            raise PinnedRuntimeError("--runtime-build-id must be a 64-character lowercase sha256 build id.",
                                     kind="invalid_request")
        if build_id == target["runtime_build_id"]:
            basis = "active_signed_catalog"
        elif build_id == target.get("rollback_runtime_build_id"):
            basis = "catalog_rollback"
        else:
            basis = "explicit_managed_build_unpinned"
    try:
        record = _installed_record(root, build_id)
    except PinnedRuntimeError as exc:
        if exc.kind == "build_missing" and basis == "active_signed_catalog":
            exc.target = target["target_name"]
            exc.catalog_expiry = catalog.get("expiry")
            rollback = target.get("rollback_runtime_build_id")
            if isinstance(rollback, str) and _SHA256.fullmatch(rollback):
                exc.rollback_build_id = rollback
                exc.rollback_present = _rollback_recorded(root, rollback)
            if runtime_build_id is None:
                exc.selected_alternative = _selected_alternative(root, target, catalog, binary_name)
        raise
    binary, entry, verified_files, metadata, _cli_registered = _verify_bench_package(root, build_id, record,
                                                                                     binary_name)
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
            "expiry": catalog.get("expiry"),
        },
        "package_verification": "runtime_locks._package_root passed; %d registry files matched size and sha256" % verified_files,
        "bench_tool": {"name": binary_name, "sha256": entry.get("sha256"), "size_bytes": entry.get("size_bytes")},
        "selected_runtime_build_id": selected_build,
        "differs_from_selected_runtime": selected_build != build_id if selected_build else None,
        "selected_runtime_id": selected.get("runtime_id") if selected else None,
    }
    return {"binary_path": str(binary), "identity": identity}
