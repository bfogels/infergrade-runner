#!/usr/bin/env python3
"""Private offline verifier for one finalized local MMLU-Pro study bundle (experimental lab tooling).

Reads fixed JSON paths under a finalized Runner output directory and parses them as strict JSON
(duplicate keys at any level, NaN/Infinity and overflowing numbers, and nesting deeper than
MAX_JSON_DEPTH containers, checked before decoding, are refused;
nothing from the bundle is imported or executed). Link boundary: the selected directory itself and
every path component inside it must not be a symbolic link, and files must be regular; directories
*above* the selected one are not inspected (macOS commonly reaches temp and home folders through
symlinked parents such as /var or /tmp). It recomputes the
``infergrade.study_capture`` commitment with this checkout's Runner code and this checkout's trusted
MMLU-Pro scorer parser (``containers/capability-mmlu-pro/runner.py``).

Required before a digest is reported:

- the run completed (``progress.json``), validated (``validation.json``, root ``summary.json`` and
  ``manifest.json``) and was not simulated, and every result record names a local execution mode;
- the selection lists agree with the check objects, with exactly one ``mmlu_pro_reference_v1`` check
  among any others (only the MMLU-Pro study is verified);
- each summary profile, its result id and its completed progress path match together, every manifest
  result path is used exactly once (``results/<profile>.json`` with either native separator), and each
  stored record names that profile and id;
- every profile agrees on the selection and reports a completed deployment and capability run.
  Its MMLU-Pro identity, scoring policy, counts and outcomes agree with the study summary;
- one full model digest everywhere it is stated (root summary, ``provenance/model_artifact.json``,
  its artifact resolution when present, and each result record);
- every embedded placement receipt equals its persisted ``artifacts/runtime-placement/<id>.json``;
- the study commitment builds (internally consistent evidence; see infergrade.study_capture).

Output is one JSON object on stdout: allowlisted counts, the study digest, a disposition and the
limitation. With ``--expected-study-digest`` (retained independently, for example from the run's
operator), a different digest is refused. Refusals print only a stable reason code; no raw label, item
data or path is ever printed, and nothing is written into the bundle.

Exit status: 0 verified, 1 refused, 2 usage error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import runpy
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "python", "runner-core", "src"))

from infergrade import study_capture, study_runtime  # noqa: E402
from infergrade.runtime_placement import validated_runtime_placement  # noqa: E402

VERIFIER_VERSION = "private_study_verifier_v2"
CLAIM_SCOPE = "The mmlu_pro_reference_v1 study of this bundle only; other selected checks are not verified."
BENCHMARK_ID = "mmlu_pro_reference_v1"
TRUSTED_SCORER = os.path.join(REPO_ROOT, "containers", "capability-mmlu-pro", "runner.py")
LOCAL_MODES = ("local_native", "local_container")
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 64  # containers ([ or {) nested; Runner bundle documents use far fewer
LIMITATION = ("Internal consistency only: the bundle's evidence agrees with itself, with this checkout's Runner "
              "protocol derivation and with this checkout's scorer parser. It does not show the bundle is "
              "authentic, that the model bytes match, or that the study is eligible for comparison. A matching "
              "independently retained digest shows only that the evidence is unchanged since that digest was taken.")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_INVOCATION = re.compile(r"[0-9a-f]{32}")
_TOKEN = re.compile(r"[a-z0-9][a-z0-9_]{0,63}")

REASONS = (
    "bundle_unreadable", "path_not_regular", "json_invalid", "run_not_completed", "bundle_invalid",
    "simulated_run", "not_local_run", "bundle_identity_mismatch", "selection_not_single_mmlu_pro",
    "model_digest_inconsistent", "placement_persisted_missing", "placement_persisted_mismatch",
    "placement_receipt_invalid", "trusted_scorer_unavailable", "expected_digest_invalid",
    "expected_digest_mismatch", "document_malformed", "selection_inconsistent", "result_membership_mismatch",
    "profile_not_completed", "profile_study_missing", "profile_study_mismatch", "json_duplicate_key",
    "json_non_finite_number", "json_too_deep",
) + ("commitment_version_invalid",) + study_runtime.REASONS \
    + tuple("commitment_" + reason for reason in study_capture.REASONS)


class Refusal(Exception):
    def __init__(self, reason: str):
        assert reason in REASONS, reason
        super().__init__(reason)
        self.reason = reason


class Bundle:
    """Read-only access to fixed relative paths under one bundle root, with links refused."""

    def __init__(self, root: str):
        # Strip a trailing slash or "/." without resolving symlinks or collapsing "..".
        if not root:
            raise Refusal("bundle_unreadable")
        root = os.fspath(Path(root))
        try:
            info = os.lstat(root)
        except OSError:
            raise Refusal("bundle_unreadable")
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise Refusal("path_not_regular")
        self.root = root

    def _open(self, relative: str):
        parts = relative.split("/")
        if any(part in ("", ".", "..") for part in parts):
            raise Refusal("path_not_regular")
        current = self.root
        for index, part in enumerate(parts):
            current = os.path.join(current, part)
            try:
                info = os.lstat(current)
            except FileNotFoundError:
                raise
            except OSError:
                raise Refusal("bundle_unreadable")
            last = index == len(parts) - 1
            if stat.S_ISLNK(info.st_mode) or (last and not stat.S_ISREG(info.st_mode)) \
                    or (not last and not stat.S_ISDIR(info.st_mode)):
                raise Refusal("path_not_regular")
        if info.st_size > MAX_JSON_BYTES:
            raise Refusal("json_invalid")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            descriptor = os.open(current, flags)
        except OSError:
            raise Refusal("path_not_regular")
        handle = os.fdopen(descriptor, "r", encoding="utf-8")
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            handle.close()
            raise Refusal("path_not_regular")
        return handle

    def json(self, relative: str, missing: str = "bundle_unreadable") -> Any:
        try:
            with self._open(relative) as handle:
                return strict_json(handle.read())
        except FileNotFoundError:
            raise Refusal(missing)
        except UnicodeDecodeError:
            raise Refusal("json_invalid")

    def jsonl(self, relative: str) -> List[Any]:
        try:
            with self._open(relative) as handle:
                return [strict_json(line) for line in handle if line.strip(" \t\r\n")]
        except FileNotFoundError:
            raise Refusal("bundle_unreadable")
        except UnicodeDecodeError:
            raise Refusal("json_invalid")


class _StrictJsonError(ValueError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _no_duplicate_keys(pairs: List[Any]) -> Dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _StrictJsonError("json_duplicate_key")
    return dict(pairs)


def _no_constant(name: str) -> Any:
    raise _StrictJsonError("json_non_finite_number")  # NaN, Infinity, -Infinity


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise _StrictJsonError("json_non_finite_number")  # e.g. 1e999
    return value


def json_depth_within(text: str, limit: int = MAX_JSON_DEPTH) -> bool:
    """True when no container in ``text`` nests deeper than ``limit``.

    A bounded lexical pass over the raw text (strings skipped), done before decoding, so the bound does not
    depend on the decoder implementation or the interpreter recursion limit and covers fields the verifier
    later ignores. Malformed text is left for the decoder to refuse."""
    depth = 0
    in_string = escaped = False
    for token in text:
        if in_string:
            if escaped:
                escaped = False
            elif token == "\\":
                escaped = True
            elif token == '"':
                in_string = False
        elif token == '"':
            in_string = True
        elif token in "[{":
            depth += 1
            if depth > limit:
                return False
        elif token in "]}":
            depth -= 1
    return True


def strict_json(text: str) -> Any:
    """Parse one JSON document: excessive nesting, duplicate keys at any level and non-finite numbers are refused."""
    if not json_depth_within(text):
        raise Refusal("json_too_deep")
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_no_constant,
                          parse_float=_finite_float)
    except _StrictJsonError as exc:
        raise Refusal(exc.reason)
    except RecursionError:
        raise Refusal("json_too_deep")
    except ValueError:
        raise Refusal("json_invalid")


def trusted_prediction_letter(path: str = TRUSTED_SCORER) -> Callable[[str], Optional[str]]:
    """The scorer parser from this checkout (never from the bundle)."""
    try:
        function = runpy.run_path(path).get("_prediction_letter")
    except Exception:  # noqa: BLE001 - any failure to load the trusted file is a refusal
        raise Refusal("trusted_scorer_unavailable")
    if not callable(function):
        raise Refusal("trusted_scorer_unavailable")
    return function


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _dict(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise Refusal("document_malformed")
    return value


def _tokens(value: Any) -> List[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and _TOKEN.fullmatch(v) for v in value) \
            or len(set(value)) != len(value):
        raise Refusal("document_malformed")
    return value


def _result_path(value: Any, profile: str) -> str:
    """The exact ``results/<profile>.json`` with either native separator, as runner.py writes it."""
    if not isinstance(value, str) or value.replace("\\", "/") != "results/%s.json" % profile \
            or value.count("/") + value.count("\\") != 1:
        raise Refusal("result_membership_mismatch")
    return "results/%s.json" % profile


def _selection(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Reconcile the selection lists and check objects; exactly one MMLU-Pro check among any others."""
    selection = _dict(summary.get("benchmark_selection"))
    checks = selection.get("benchmark_checks")
    if not isinstance(checks, list) or not checks or not all(isinstance(c, dict) for c in checks):
        raise Refusal("document_malformed")
    ids = [c.get("check_id") for c in checks]
    if not all(isinstance(i, str) and _TOKEN.fullmatch(i) for i in ids) or len(set(ids)) != len(ids):
        raise Refusal("selection_inconsistent")
    if selection.get("benchmark_check_ids") != ids or summary.get("benchmark_check_ids") != ids:
        raise Refusal("selection_inconsistent")
    matches = [c for c in checks if c["check_id"] == BENCHMARK_ID]
    if len(matches) != 1:
        raise Refusal("selection_not_single_mmlu_pro")
    return matches[0]


def _check_profile(record: Dict[str, Any], summary: Dict[str, Any], study: Dict[str, Any]) -> None:
    capability = _dict(record.get("capability"))
    if capability.get("capability_status") != "completed" or record["deployment"].get("deployment_status") != "completed":
        raise Refusal("profile_not_completed")

    # The request may include non-capability checks. Compare the full request separately
    # from the capability subset that actually ran on this profile.
    selected = _tokens(capability.get("selected_benchmark_check_ids"))
    if (not study_capture._strict_equal(capability.get("benchmark_selection"), summary["benchmark_selection"])
            or BENCHMARK_ID not in selected or not set(selected).issubset(summary["benchmark_check_ids"])):
        raise Refusal("selection_inconsistent")
    coverage = _dict(capability.get("benchmark_coverage"))
    if (coverage.get("planned_benchmark_ids") != selected
            or BENCHMARK_ID not in _tokens(coverage.get("executed_benchmark_ids"))
            or BENCHMARK_ID not in _tokens(coverage.get("scored_benchmark_ids"))
            or BENCHMARK_ID in _tokens(coverage.get("missing_benchmark_ids"))):
        raise Refusal("selection_inconsistent")

    recorded = _dict(capability.get("benchmark_results")).get(BENCHMARK_ID)
    if recorded is None:
        raise Refusal("profile_study_missing")
    # A resumed run can reuse the original answers but time the scoring phase
    # again. All other study fields must agree, including per-item receipts.
    original = dict(study)
    profile = dict(_dict(recorded))
    original.pop("phase_timings", None)
    profile.pop("phase_timings", None)
    if not study_capture._strict_equal(profile, original):
        raise Refusal("profile_study_mismatch")


def verify_bundle(root: str, expected_study_digest: Optional[str] = None,
                  prediction_letter: Optional[Callable[[str], Optional[str]]] = None,
                  commitment_version: int = 1) -> Dict[str, Any]:
    """Allowlisted verification report for the MMLU-Pro study of one bundle, or Refusal.

    ``commitment_version=2`` must be chosen explicitly; it also binds the runtime (study_runtime)."""
    if type(commitment_version) is not int or commitment_version not in (1, 2):  # True, 2.0 and "2" are refused
        raise Refusal("commitment_version_invalid")
    try:
        return _verify_bundle(root, expected_study_digest, prediction_letter, commitment_version)
    except Refusal:
        raise
    except RecursionError:
        raise Refusal("json_too_deep")
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError):
        # Any document of an unexpected shape fails closed with a reason code, never a traceback.
        raise Refusal("document_malformed")


def _verify_bundle(root: str, expected_study_digest: Optional[str],
                   prediction_letter: Optional[Callable[[str], Optional[str]]],
                   commitment_version: int = 1) -> Dict[str, Any]:
    if expected_study_digest is not None and not _is_sha(expected_study_digest):
        raise Refusal("expected_digest_invalid")
    bundle = Bundle(root)
    progress = _dict(bundle.json("progress.json"))
    manifest = _dict(bundle.json("manifest.json"))
    validation = _dict(bundle.json("validation.json"))
    summary = _dict(bundle.json("summary.json"))
    if summary.get("simulated") is not False:
        raise Refusal("simulated_run")
    if progress.get("status") != "completed" or progress.get("current_stage") != "completed":
        raise Refusal("run_not_completed")
    status = _dict(manifest.get("status"))
    if validation.get("valid") is not True or _dict(summary.get("validation")).get("valid") is not True \
            or status.get("validation_status") != "valid" or status.get("execution_status") != "completed" \
            or status.get("capability_status") != "completed" or status.get("deployment_status") != "completed":
        raise Refusal("bundle_invalid")
    bundle_id = summary.get("bundle_id")
    if not isinstance(bundle_id, str) or not bundle_id or progress.get("bundle_id") != bundle_id \
            or manifest.get("bundle_id") != bundle_id:
        raise Refusal("bundle_identity_mismatch")
    backend_config = _dict(bundle.json("provenance/backend_config.json"))
    if backend_config.get("simulate") is not False:
        raise Refusal("simulated_run")
    selection_check = _selection(summary)

    # Result membership: each profile, its stored ID and its completed progress path together (runner.py:586-615).
    profiles = _tokens(summary.get("deployment_profiles"))
    ids = summary.get("result_ids")
    manifest_paths = _dict(manifest.get("files")).get("results")
    completed = _dict(progress.get("deployment_profiles"))
    if not profiles or not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids) \
            or len(set(ids)) != len(ids) or len(ids) != len(profiles) \
            or type(summary.get("result_count")) is not int or summary["result_count"] != len(profiles) \
            or not isinstance(manifest_paths, list) or len(manifest_paths) != len(profiles) \
            or set(completed) != set(profiles):
        raise Refusal("result_membership_mismatch")
    declared = [p.replace("\\", "/") if isinstance(p, str) else None for p in manifest_paths]
    if len(set(declared)) != len(declared):
        raise Refusal("result_membership_mismatch")
    records = []
    for profile, result_id in zip(profiles, ids):
        entry = _dict(completed[profile])
        if entry.get("status") != "completed":
            raise Refusal("profile_not_completed")
        path = _result_path(entry.get("result_path"), profile)
        if entry.get("result_id") != result_id or path not in declared:
            raise Refusal("result_membership_mismatch")
        declared.remove(path)
        record = _dict(bundle.json(path))
        if record.get("bundle_id") != bundle_id or record.get("result_id") != result_id \
                or _dict(record.get("deployment")).get("deployment_profile_id") != profile:
            raise Refusal("result_membership_mismatch")
        execution = _dict(record.get("execution"))
        if execution.get("simulated") is not False:
            raise Refusal("simulated_run")
        if execution.get("execution_mode") not in LOCAL_MODES:
            raise Refusal("not_local_run")
        records.append(record)
    if declared:
        raise Refusal("result_membership_mismatch")

    artifact = summary.get("artifact_sha256")
    model = _dict(bundle.json("provenance/model_artifact.json"))
    stated = [artifact, model.get("quant_artifact_sha256")]
    if model.get("artifact_resolution") is not None:
        stated.append(_dict(model["artifact_resolution"]).get("sha256"))
    stated.extend(_dict(record.get("configuration")).get("quant_artifact_sha256") for record in records)
    if not all(_is_sha(value) for value in stated) or len(set(stated)) != 1:
        raise Refusal("model_digest_inconsistent")

    base = "artifacts/capability/%s/" % BENCHMARK_ID
    study_summary = _dict(bundle.json(base + "summary.json"))
    predictions = bundle.jsonl(base + "predictions.jsonl")
    cases = bundle.jsonl(base + "cases.jsonl")
    for row in predictions:
        embedded = row.get("runtime_placement") if isinstance(row, dict) else None
        receipt = validated_runtime_placement(embedded)
        if receipt is None:
            continue  # the commitment refuses missing or invalid embedded receipts with its own reason
        if not _INVOCATION.fullmatch(receipt["invocation_id"]):
            raise Refusal("placement_receipt_invalid")
        persisted = bundle.json("artifacts/runtime-placement/%s.json" % receipt["invocation_id"],
                                missing="placement_persisted_missing")
        if not study_capture._strict_equal(persisted, embedded) or validated_runtime_placement(persisted) is None:
            raise Refusal("placement_persisted_mismatch")

    binding = None
    if commitment_version == 2:
        files = _dict(manifest.get("files"))
        declared_receipt = files.get("runtime_receipt")
        receipt = bundle.json(declared_receipt) if declared_receipt == study_runtime.RUNTIME_RECEIPT_ARTIFACT_PATH \
            else None
        try:
            binding = study_runtime.runtime_binding(bundle_id, progress, records, files, receipt)
        except study_runtime.RuntimeBindingError as exc:
            raise Refusal(exc.reason)
    letter = prediction_letter or trusted_prediction_letter()
    try:
        commitment = study_capture.build_study_commitment(artifact, study_summary, predictions, cases,
                                                          selection_check, letter, binding)
    except study_capture.StudyCommitmentError as exc:
        raise Refusal("commitment_" + exc.reason)
    for record in records:
        _check_profile(record, summary, study_summary)
    digest = commitment["study_commitment_sha256"]
    if expected_study_digest is not None and digest != expected_study_digest:
        raise Refusal("expected_digest_mismatch")
    report = {
        "verifier_version": VERIFIER_VERSION,
        "claim_scope": CLAIM_SCOPE,
        "disposition": "matches_retained_digest" if expected_study_digest else "internally_consistent",
        "study_commitment_sha256": digest,
        "commitment_version": commitment["commitment_version"],
        "counts": dict(commitment["counts"], profiles_checked=len(records)),
        "limitation": LIMITATION,
    }
    if binding is not None:
        report["runtime_binding_state"] = binding["state"]
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Private offline verifier for one finalized local MMLU-Pro study.")
    parser.add_argument("--bundle", required=True, help="finalized Runner output directory (read only)")
    parser.add_argument("--expected-study-digest", help="independently retained study_commitment_sha256")
    parser.add_argument("--commitment-version", type=int, choices=(1, 2), default=1,
                        help="2 also binds the runtime receipt (native) or records it as unbound (container)")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 2
    try:
        report = verify_bundle(args.bundle, args.expected_study_digest, commitment_version=args.commitment_version)
    except Refusal as exc:
        print(json.dumps({"verifier_version": VERIFIER_VERSION, "disposition": "refused", "reason": exc.reason,
                          "limitation": LIMITATION}, sort_keys=True))
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
