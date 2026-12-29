"""Bind the runtime that produced a local study to the study, from bundle evidence only (experimental).

``runtime_binding`` is pure: it reads no files and starts nothing. A native study must carry one full runtime
receipt artifact that passes the upload validator, a type-identical compact receipt on every profile result,
a matching lock summary in progress, and a lock id that recomputes from this bundle id and the receipt's
role files (ownership). A container study is explicitly unbound. Nothing about templates or eligibility is
inferred. scripts/verify_private_study.py is the command.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional

from infergrade.runtime_locks import RUNTIME_LOCK_VERSION, _lock_id, _role_bindings
from infergrade.study_capture import _strict_equal
from infergrade.transport import RUNTIME_RECEIPT_ARTIFACT_PATH, _validate_runtime_receipt_artifact_for_upload

BINDING_VERSION = "infergrade_study_runtime_binding_v1"
REASONS = (
    "execution_mode_inconsistent",
    "runtime_receipt_unexpected",
    "runtime_receipt_artifact_missing",
    "runtime_receipt_invalid",
    "runtime_receipt_mismatch",
    "runtime_lock_mismatch",
    "runtime_lock_not_owned",
    "runtime_roles_incomplete",
    "runtime_role_holder_invalid",
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BOUND_KEYS = frozenset(("binding_version", "state", "lock_id_scheme", "runtime_lock_id", "runtime_build_id",
                         "content_manifest_sha256", "locked_roles", "verification"))
_VERIFIED = {"prelaunch": "passed", "postrun": "passed", "silent_substitution_allowed": False}
# Fields the public lock summary in progress.json shares with the compact receipt.
_SHARED_LOCK_FIELDS = ("runtime_lock_id", "runtime_build_id", "runtime_family", "runtime_interface",
                       "content_scope", "origin", "maturity", "provenance_strength", "provenance_evidence",
                       "locked_roles")


_NATIVE_REQUIRED_ROLES = frozenset(("cli", "server"))
_NATIVE_ROLES = ("cli", "perplexity", "server")


def _native_roles(roles: Any) -> bool:
    """A runnable native lock has cli and server (runtime_locks refuses to lock without both), plus at most
    perplexity, as unique strings in sorted order (the order runtime_locks uses for lock ids and receipts)."""
    return (type(roles) is list and all(type(role) is str for role in roles) and roles == sorted(set(roles))
            and _NATIVE_REQUIRED_ROLES <= set(roles) <= set(_NATIVE_ROLES))


class RuntimeBindingError(ValueError):
    def __init__(self, reason: str):
        if reason not in REASONS:
            raise AssertionError("unregistered runtime binding reason %r" % reason)
        super().__init__(reason)
        self.reason = reason


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def runtime_binding(bundle_id: str, progress: Mapping[str, Any], records: List[Mapping[str, Any]],
                    manifest_files: Mapping[str, Any], receipt_artifact: Optional[Any]) -> Dict[str, Any]:
    """Return the runtime binding for one bundle's results, or raise RuntimeBindingError with a stable reason."""
    if not records:
        raise RuntimeBindingError("execution_mode_inconsistent")
    modes = {(_mapping(r.get("execution")).get("execution_mode"),
              _mapping(r.get("configuration")).get("backend_execution")) for r in records}
    compact = [_mapping(r.get("execution")).get("runtime_receipt") for r in records]
    lock_summary = progress.get("runtime_lock")
    declared = _mapping(manifest_files).get("runtime_receipt")
    if modes == {("local_container", "container")}:
        # Runner omits these keys for container runs. Any present value, even False, 0 or [], is refused.
        if any("runtime_receipt" in _mapping(r.get("execution")) for r in records) or "runtime_lock" in progress \
                or "runtime_receipt" in _mapping(manifest_files) or receipt_artifact is not None:
            raise RuntimeBindingError("runtime_receipt_unexpected")
        return {"binding_version": BINDING_VERSION, "state": "not_bound", "reason": "container_execution"}
    if modes != {("local_native", "native")}:
        raise RuntimeBindingError("execution_mode_inconsistent")
    if declared != RUNTIME_RECEIPT_ARTIFACT_PATH or receipt_artifact is None:
        raise RuntimeBindingError("runtime_receipt_artifact_missing")
    try:
        # Full contract: fields, provenance tuple, prelaunch and postrun passed, files, manifest digest.
        _validate_runtime_receipt_artifact_for_upload(receipt_artifact, [dict(r) for r in records])
    except ValueError:
        raise RuntimeBindingError("runtime_receipt_invalid")
    expected = {key: value for key, value in receipt_artifact.items() if key != "files"}
    files = receipt_artifact["files"]
    # The upload check compares with ==, so 2.0 passes for 2: role_files must be the typed projection of files,
    # and every compact copy must equal the artifact type-strictly.
    if not _strict_equal(expected["role_files"], [item for item in files if item["roles"]]) \
            or not all(_strict_equal(item, expected) for item in compact):
        raise RuntimeBindingError("runtime_receipt_mismatch")
    lock_summary = _mapping(lock_summary)
    if not _strict_equal(lock_summary.get("lock_version"), RUNTIME_LOCK_VERSION) \
            or not all(key in lock_summary and _strict_equal(lock_summary[key], expected.get(key))
                       for key in _SHARED_LOCK_FIELDS) \
            or not _strict_equal(lock_summary.get("file_count"), expected["content_manifest_file_count"]):
        raise RuntimeBindingError("runtime_lock_mismatch")  # lock_version: the version _lock_id hashes
    roles = expected["locked_roles"]
    if not _native_roles(roles):  # the upload schema also admits cli+perplexity and perplexity+server
        raise RuntimeBindingError("runtime_roles_incomplete")
    # Exactly one file holds each locked role (runtime_locks._check_lock_binding); one file may hold several.
    if any(sum(role in item["roles"] for item in files) != 1 for role in roles):
        raise RuntimeBindingError("runtime_role_holder_invalid")
    build_id = expected["runtime_build_id"]
    if expected["runtime_lock_id"] == _lock_id(bundle_id, build_id, roles, _role_bindings(files)):
        scheme = "role_bound"
    elif expected["runtime_lock_id"] == _lock_id(bundle_id, build_id, roles):
        scheme = "legacy"  # binds role names and contents, not which file held each role
    else:
        raise RuntimeBindingError("runtime_lock_not_owned")
    return {
        "binding_version": BINDING_VERSION,
        "state": "bound",
        "lock_id_scheme": scheme,
        "runtime_lock_id": expected["runtime_lock_id"],
        "runtime_build_id": build_id,
        "content_manifest_sha256": expected["content_manifest_sha256"],
        "locked_roles": list(roles),
        "verification": dict(expected["verification"]),
    }


def validated_binding(binding: Any) -> Dict[str, Any]:
    """Accept exactly the two shapes ``runtime_binding`` returns, with exact field types; raise ValueError."""
    if not isinstance(binding, dict):
        raise ValueError("binding must be a dict")
    if _strict_equal(binding, {"binding_version": BINDING_VERSION, "state": "not_bound",
                               "reason": "container_execution"}):
        return binding
    roles = binding.get("locked_roles")
    if set(binding) != _BOUND_KEYS or binding.get("binding_version") != BINDING_VERSION \
            or binding.get("state") != "bound" or binding.get("lock_id_scheme") not in ("role_bound", "legacy") \
            or not all(type(binding.get(key)) is str and _SHA256.fullmatch(binding[key])
                       for key in ("runtime_lock_id", "runtime_build_id", "content_manifest_sha256")) \
            or not _native_roles(roles) \
            or not _strict_equal(binding.get("verification"), _VERIFIED):
        raise ValueError("binding is not a bound or not_bound runtime binding")
    return binding
