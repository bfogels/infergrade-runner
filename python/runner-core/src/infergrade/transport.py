"""HTTP transport helpers for talking to an InferGrade Hub API."""

import hashlib
import ipaddress
import json
import os
import re
import socket
import time
import uuid
from http.client import HTTPException
from typing import Any, Dict, List, Optional, Tuple
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from infergrade.artifact_address import is_plain, without_traces
from infergrade.local_paths import is_local_model, without_local_folders
from infergrade.pairing import TokenIdentity, load_runner_profile
from infergrade.request import HUB_FORBIDDEN_RUNTIME_FIELDS
from infergrade.run_configs import build_run_config_document
from infergrade.shown_backend_flags import WITHHELD, shown_backend_flags
from infergrade.tls import verified_https_context
from infergrade.utils import env_value, read_json


# Seconds that Hub may be silent. Without a limit, a Hub that takes a request and never answers
# stops the caller for good, and a heartbeat is sent from the benchmark's own thread.
HUB_TIMEOUT_SECONDS = 30.0
UPLOAD_TIMEOUT_SECONDS = 300.0  # Hub checks and stores a whole bundle before it answers


class InsecureApiUrlError(ValueError):
    """Raised when a Hub API URL would send credentials over cleartext."""


class TokenOriginError(InsecureApiUrlError):
    """Raised when the token of the saved pairing would go to another place than the Hub it was issued by."""


class PrivateRunConfigError(ValueError):
    """A run config was not sent, because it may hold something private."""


class RunnerTokenInvalidError(RuntimeError):
    """Raised when Hub explicitly revokes or expires a paired runner token.

    `rejected` says which token the refused request carried, without showing it. None where that is not known.
    """

    def __init__(self, message: str, rejected: Optional[TokenIdentity] = None):
        super().__init__(message)
        self.rejected = rejected


class RunBundleUploadError(RuntimeError):
    """Carry the run upload phase without forwarding a server's response body."""

    def __init__(self, status: int):
        self.status = status
        super().__init__("Hub did not confirm the result upload (HTTP %d)." % status)


class BundleUploadTimeoutError(urllib_error.URLError):
    """Hub did not answer an upload in time, which does not say whether it stored the bundle."""

    def __str__(self) -> str:
        return ("Hub did not answer the upload in time. It may have stored the result anyway, "
                "so check in Hub before you upload or run it again.")


class RunnerConnectionError(RuntimeError):
    """Raised when Hub does not acknowledge registration, readiness or job completion."""


RUNNER_TOKEN_INVALID_MESSAGE = "Runner token revoked or expired. Run 'infergrade pair' to re-pair."
RUNTIME_RECEIPT_ARTIFACT_PATH = "artifacts/receipts/runtime_receipt.json"
RUNTIME_RECEIPT_ARTIFACT_MAX_BYTES = 4 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"^[a-f0-9]{64}$")
_RUNTIME_RECEIPT_REQUIRED = {
    "receipt_version", "runtime_lock_id", "runtime_build_id", "runtime_family",
    "runtime_interface", "content_scope", "origin", "provenance_strength",
    "provenance_evidence", "locked_roles", "content_manifest_file_count",
    "content_manifest_sha256", "role_files", "verification",
}


def _is_local_http_api_host(host: str) -> bool:
    """Return true when cleartext HTTP is limited to the local machine."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_secure_api_url(api_url: str) -> str:
    """Return a normalized API URL or refuse cleartext non-local Hub URLs."""
    resolved = str(api_url or "").strip()
    parsed = urllib_parse.urlsplit(resolved)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if scheme == "https" and host:
        return resolved
    if scheme == "http" and _is_local_http_api_host(host):
        return resolved
    raise InsecureApiUrlError(
        "Refusing Hub API URL %r. Use https:// for hosted Hub URLs; "
        "http:// is allowed only for localhost or loopback IP addresses." % resolved
    )


def api_origin(api_url: Any) -> Optional[Tuple[str, str, int]]:
    """Scheme, host and effective port of a Hub URL, in the one form that equal origins share. None where there is none.

    Case, a port that is the scheme's own, one dot at the end of a host name, the spelling of an IP address and the
    two spellings of an international name make no difference. Nothing is looked up: `localhost`, `127.0.0.1` and
    `[::1]` are three hosts, and two ports of one host are two origins. A URL with a user name or a backslash before
    its path has no origin here, because programs do not agree on which host such a URL names.
    """
    try:
        parsed = urllib_parse.urlsplit(str(api_url or "").strip())
        scheme, host, port = parsed.scheme.lower(), parsed.hostname or "", parsed.port
    except ValueError:
        return None
    if scheme not in ("http", "https") or "@" in parsed.netloc or "\\" in parsed.netloc:
        return None
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        try:
            host = host.encode("idna").decode("ascii").lower()  # as Python itself writes it when it connects
        except UnicodeError:
            return None
        host = host[:-1] if host.endswith(".") else host
    if not host:
        return None
    return scheme, host, port if port is not None else {"http": 80, "https": 443}[scheme]


def _shown_origin(origin: Tuple[str, str, int]) -> str:
    scheme, host, port = origin
    return "%s://%s%s" % (scheme, "[%s]" % host if ":" in host else host, "" if port == {"http": 80, "https": 443}[scheme] else ":%d" % port)


def _keep_with_its_hub(token: str, api_url: Optional[str], profile: Dict[str, Any]) -> None:
    """Refuse to send the token of the saved pairing anywhere but to the origin it was paired with.

    The token is known by its value, whichever way it came here: read from the profile now, handed over by a caller
    that read it there, or copied into the environment. Any other token is one that somebody gave for the destination
    they named, and goes there.
    """
    if not token or token != str(profile.get("access_token") or "").strip():
        return
    paired, asked = api_origin(profile.get("api_url")), api_origin(api_url)
    if paired is None:
        raise TokenOriginError("The saved pairing does not name its Hub, so its token is not sent. Run `infergrade pair` again.")
    if paired != asked:
        raise TokenOriginError("This machine is paired with %s, and that pairing's token is sent nowhere else%s. Leave out --api-url, or pair with the other Hub first." % (
            _shown_origin(paired), ", also not to %s" % _shown_origin(asked) if asked else ""))


def require_token_for(api_url: str, api_token: str = None, run_token: str = None) -> bool:
    """Whether there is a token for this URL. TokenOriginError where it is the saved pairing's and this is another Hub.

    Every request checks this itself. A command asks it first, so that it refuses before it prepares anything.
    """
    return "Authorization" in _request_headers(api_token=api_token, run_token=run_token, api_url=api_url)


def _resolve_api_token(api_token: str = None, profile: Optional[Dict[str, Any]] = None) -> str:
    """Return the explicit API token or fall back to the environment, then to the saved pairing."""
    profile = (load_runner_profile() or {}) if profile is None else profile
    return (
        api_token
        or env_value("INFERGRADE_HUB_TOKEN")
        or env_value("INFERGRADE_API_TOKEN")
        or profile.get("access_token")
        or ""
    ).strip()


def _resolve_run_token(run_token: str = None) -> str:
    """Return the explicit run token or fall back to the environment."""
    return (run_token or env_value("INFERGRADE_RUN_TOKEN") or "").strip()


def _request_headers(api_token: str = None, run_token: str = None, content_type: str = None, *, api_url: str = None) -> Dict[str, str]:
    """Build request headers shared by runner-to-API calls. `api_url` is where they go: without it the saved pairing's token is refused."""
    headers: Dict[str, str] = {}
    profile = load_runner_profile() or {}
    resolved_token = _resolve_run_token(run_token) or _resolve_api_token(api_token, profile)
    _keep_with_its_hub(resolved_token, api_url, profile)
    if content_type:
        headers["Content-Type"] = content_type
    if resolved_token:
        headers["Authorization"] = "Bearer %s" % resolved_token
    return headers


class _NoRedirect(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _json_request(
    api_url: str,
    path: str,
    method: str = "GET",
    payload: Dict[str, Any] = None,
    params: Dict[str, Any] = None,
    api_token: str = None,
    run_token: str = None,
    idempotency_key: str = None,
    timeout: Optional[float] = None,
    *,
    auth_headers: Optional[Dict[str, str]] = None,
    follow_redirects: bool = True,
) -> Tuple[int, Dict[str, Any]]:
    """Send a JSON request to the InferGrade API and return status plus body.

    A token never follows a redirect: urllib would copy it to whatever host the answer names, so it goes with the first
    request only. Where `follow_redirects` is off, a redirect is returned as the answer it is.
    Hub may be silent for `timeout` seconds, or HUB_TIMEOUT_SECONDS. After that this raises URLError, as for a lost connection.
    """
    url = require_secure_api_url(api_url).rstrip("/") + path
    if params:
        query = urllib_parse.urlencode({key: value for key, value in params.items() if value is not None})
        if query:
            url += ("&" if "?" in url else "?") + query
    body = None
    headers = dict(auth_headers) if auth_headers is not None else _request_headers(api_token=api_token, run_token=run_token, api_url=api_url)
    authorization = headers.pop("Authorization", None)
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(url, data=body, headers=headers, method=method.upper())
    if authorization:
        req.add_unredirected_header("Authorization", authorization)
    try:
        context = verified_https_context(url)
        limit = HUB_TIMEOUT_SECONDS if timeout is None else timeout
        if follow_redirects:
            opened = urllib_request.urlopen(req, context=context, timeout=limit)
        else:
            opener = urllib_request.build_opener(_NoRedirect(), urllib_request.HTTPSHandler(context=context))
            opened = opener.open(req, timeout=limit)
        with opened as response:
            status = response.getcode()
            text = response.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        status = exc.code
        try:
            text = exc.read().decode("utf-8")
        except InterruptedError:
            raise
        except socket.timeout:  # the status is an answer, also where the rest of it never comes
            text = ""
        except (OSError, HTTPException, UnicodeDecodeError):
            if follow_redirects:
                raise
            # A truncated error body must not turn a known refusal into a lost acknowledgement.
            text = ""
    except socket.timeout as exc:  # urllib leaves this bare when the wait is for the answer
        raise urllib_error.URLError(exc) from None
    try:
        parsed = json.loads(text) if text else {}
    except ValueError:
        parsed = {"error": text[:200] if text else ""}
    if (status == 401 and isinstance(parsed, dict)
            and _api_error_code(parsed) in {"runner_token_revoked", "runner_token_expired"}):
        raise RunnerTokenInvalidError(RUNNER_TOKEN_INVALID_MESSAGE, TokenIdentity((authorization or "").partition(" ")[2]))
    return status, parsed


def bundle_payload(bundle_dir: str) -> Dict[str, Any]:
    """Assemble a bundle directory into the API upload payload shape."""
    manifest = read_json(os.path.join(bundle_dir, "manifest.json"))
    validation_path = os.path.join(bundle_dir, "validation.json")
    summary_path = os.path.join(bundle_dir, "summary.json")
    validation = read_json(validation_path) if os.path.exists(validation_path) else None
    summary = read_json(summary_path) if os.path.exists(summary_path) else None
    results = []
    for relative_path in _manifest_result_paths(manifest, summary):
        results.append(read_json(os.path.join(bundle_dir, relative_path)))
    # A bundle that an earlier version wrote can hold the whole address of its model file, and a key with it.
    addresses = [((result.get("ontology") or {}).get("artifact") or {}).get("artifact_uri") for result in results]
    for address in {address for address in [(summary or {}).get("artifact_uri")] + addresses if isinstance(address, str)}:
        summary = without_traces(summary, address)
        results = [{**result, **without_traces({key: result[key] for key in ("ontology", "configuration") if key in result}, address)} for result in results]
    # The runtime receipt below is left as it is: it has digests over its own content and names its files without folders.
    manifest, results, validation, summary = without_local_folders([manifest, results, validation, summary], bundle_dir)
    payload = {
        "manifest": manifest,
        "results": results,
    }
    if validation is not None:
        payload["validation"] = validation
    payload["summary"] = summary or _summarize_payload_results(manifest, validation, results)
    receipt_path = (manifest.get("files") or {}).get("runtime_receipt")
    if receipt_path is not None:
        if receipt_path != RUNTIME_RECEIPT_ARTIFACT_PATH:
            raise ValueError(
                "manifest files.runtime_receipt must be %s" % RUNTIME_RECEIPT_ARTIFACT_PATH
            )
        receipt = read_json(os.path.join(bundle_dir, *RUNTIME_RECEIPT_ARTIFACT_PATH.split("/")))
        _validate_runtime_receipt_artifact_for_upload(receipt, results)
        payload["runtime_receipt_artifact"] = receipt
    return payload


def _validate_runtime_receipt_artifact_for_upload(
    receipt: Any,
    results: List[Dict[str, Any]],
) -> None:
    """Refuse unbounded or internally inconsistent full receipts before upload."""
    if not isinstance(receipt, dict):
        raise ValueError("runtime receipt artifact must be an object")
    encoded = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(encoded) > RUNTIME_RECEIPT_ARTIFACT_MAX_BYTES:
        raise ValueError("runtime receipt artifact exceeds the 4 MiB upload limit")
    required = _RUNTIME_RECEIPT_REQUIRED | {"files"}
    if not required.issubset(receipt) or not set(receipt).issubset(required | {"maturity"}):
        raise ValueError("runtime receipt artifact does not match the full receipt contract fields")
    if receipt.get("receipt_version") != "infergrade_runtime_receipt_v1":
        raise ValueError("runtime receipt artifact version is unsupported")
    for key, limit in (("runtime_family", 128), ("runtime_interface", 128), ("origin", 64)):
        value = receipt.get(key)
        if not isinstance(value, str) or not value.strip() or value != value.strip() or len(value) > limit:
            raise ValueError("runtime receipt artifact %s is invalid" % key)
    maturity = receipt.get("maturity")
    if maturity is not None and (
        not isinstance(maturity, str) or maturity != maturity.strip() or len(maturity) > 64
    ):
        raise ValueError("runtime receipt artifact maturity is invalid")
    for key in ("runtime_lock_id", "runtime_build_id", "content_manifest_sha256"):
        if not _SHA256_PATTERN.fullmatch(str(receipt.get(key) or "")):
            raise ValueError("runtime receipt artifact %s must be a SHA-256 digest" % key)
    locked_roles = receipt.get("locked_roles")
    if not (
        isinstance(locked_roles, list)
        and 2 <= len(locked_roles) <= 3
        and all(isinstance(role, str) for role in locked_roles)
        and len(set(locked_roles)) == len(locked_roles)
        and set(locked_roles).issubset({"cli", "server", "perplexity"})
    ):
        raise ValueError("runtime receipt artifact locked_roles are invalid")
    evidence = receipt.get("provenance_evidence")
    if receipt.get("content_scope") == "managed_package":
        if not (
            receipt.get("origin") == "managed_download"
            and receipt.get("provenance_strength") in {"checksum_verified", "independently_signed"}
            and isinstance(evidence, dict)
            and set(evidence) == {
                "kind", "registry_version", "runtime_id", "source_archive_sha256", "source_assertion_id"
            }
            and evidence.get("kind") == "managed_registry"
            and evidence.get("registry_version") == "infergrade_runtime_registry_v1"
            and isinstance(evidence.get("runtime_id"), str)
            and 1 <= len(evidence["runtime_id"]) <= 128
            and evidence["runtime_id"] == evidence["runtime_id"].strip()
            and _SHA256_PATTERN.fullmatch(str(evidence.get("source_archive_sha256") or ""))
            and _SHA256_PATTERN.fullmatch(str(evidence.get("source_assertion_id") or ""))
        ):
            raise ValueError("runtime receipt artifact managed provenance tuple is invalid")
    elif not (
        receipt.get("content_scope") == "selected_binary_set"
        and receipt.get("provenance_strength") == "local_fingerprint_only"
        and evidence == {"kind": "local_fingerprint"}
    ):
        raise ValueError("runtime receipt artifact local provenance tuple is invalid")
    verification = receipt.get("verification")
    if verification != {
        "prelaunch": "passed",
        "postrun": "passed",
        "silent_substitution_allowed": False,
    }:
        raise ValueError("runtime receipt artifact verification is invalid")
    files = receipt.get("files")
    if not isinstance(files, list) or not 1 <= len(files) <= 4096:
        raise ValueError("runtime receipt artifact files must contain between 1 and 4096 records")
    file_count = receipt.get("content_manifest_file_count")
    if isinstance(file_count, bool) or not isinstance(file_count, int) or file_count != len(files):
        raise ValueError("runtime receipt artifact file count does not match files")
    role_files = []
    covered_roles = set()
    seen_paths = set()
    file_keys = {"relative_path", "kind", "mode", "size_bytes", "sha256", "roles"}
    for record in files:
        if not isinstance(record, dict) or set(record) != file_keys:
            raise ValueError("runtime receipt artifact contains an invalid file record")
        relative_path = record.get("relative_path")
        if not (
            isinstance(relative_path, str)
            and 1 <= len(relative_path) <= 512
            and not relative_path.startswith(("/", "\\", "~"))
            and "\\" not in relative_path
            and all(part not in {"", ".", ".."} for part in relative_path.split("/"))
            and relative_path not in seen_paths
        ):
            raise ValueError("runtime receipt artifact contains an invalid relative path")
        seen_paths.add(relative_path)
        roles = record.get("roles")
        if not (
            record.get("kind") == "regular"
            and isinstance(record.get("mode"), int)
            and not isinstance(record.get("mode"), bool)
            and 0 <= record["mode"] <= 511
            and isinstance(record.get("size_bytes"), int)
            and not isinstance(record.get("size_bytes"), bool)
            and 0 <= record["size_bytes"] <= 2**50
            and _SHA256_PATTERN.fullmatch(str(record.get("sha256") or ""))
            and isinstance(roles, list)
            and len(roles) <= 3
            and all(isinstance(role, str) for role in roles)
            and len(set(roles)) == len(roles)
            and set(roles).issubset(set(locked_roles))
        ):
            raise ValueError("runtime receipt artifact contains invalid file metadata")
        if roles:
            role_files.append(record)
            covered_roles.update(roles)
    if not role_files or covered_roles != set(locked_roles) or receipt.get("role_files") != role_files:
        raise ValueError("runtime receipt artifact role_files do not cover locked_roles")
    manifest_digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if receipt.get("content_manifest_sha256") != manifest_digest:
        raise ValueError("runtime receipt artifact manifest digest does not match files")
    compact = {key: value for key, value in receipt.items() if key != "files"}
    if not results or any((result.get("execution") or {}).get("runtime_receipt") != compact for result in results):
        raise ValueError("runtime receipt artifact does not match every compact result receipt")


def _manifest_result_paths(manifest: Dict[str, Any], summary: Optional[Dict[str, Any]] = None) -> List[str]:
    """Return manifest-declared result files, rejecting unsafe paths."""
    files = manifest.get("files") or {}
    result_paths = files.get("results") if isinstance(files, dict) else None
    if result_paths is None:
        legacy_stems = (summary or {}).get("deployment_profiles") or (summary or {}).get("result_ids") or []
        if not isinstance(legacy_stems, list) or not legacy_stems:
            raise ValueError("manifest files.results is required when summary deployment/result ids are unavailable")
        result_paths = ["results/%s.json" % item for item in legacy_stems]
    if not isinstance(result_paths, list):
        raise ValueError("manifest files.results must be a list")
    normalized = []
    for raw_path in result_paths:
        relative_path = str(raw_path or "").strip()
        if not relative_path:
            continue
        if os.path.isabs(relative_path):
            raise ValueError("manifest result path must be relative: %s" % relative_path)
        clean_path = os.path.normpath(relative_path)
        if clean_path.startswith("..%s" % os.sep) or clean_path == "..":
            raise ValueError("manifest result path escapes bundle directory: %s" % relative_path)
        parts = clean_path.split(os.sep)
        if len(parts) != 2 or parts[0] != "results" or not parts[1].endswith(".json"):
            raise ValueError("manifest result path must be results/<name>.json: %s" % relative_path)
        normalized.append(clean_path)
    return normalized


def _summarize_payload_results(
    manifest: Dict[str, Any],
    validation: Optional[Dict[str, Any]],
    results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build an upload summary from the selected payload results only."""
    return {
        "bundle_id": manifest["bundle_id"],
        "result_count": len(results),
        "result_ids": [item["result_id"] for item in results],
        "benchmark_subject_ids": sorted(
            {
                item.get("ontology", {}).get("benchmark_subject", {}).get("subject_id")
                for item in results
                if item.get("ontology", {}).get("benchmark_subject", {}).get("subject_id")
            }
        ),
        "checkpoints": sorted(
            {
                item.get("ontology", {}).get("checkpoint", {}).get("checkpoint_name")
                for item in results
                if item.get("ontology", {}).get("checkpoint", {}).get("checkpoint_name")
            }
        ),
        "model_families": sorted(
            {
                item.get("ontology", {}).get("model_family", {}).get("family_name")
                for item in results
                if item.get("ontology", {}).get("model_family", {}).get("family_name")
            }
        ),
        "deployment_profiles": [item.get("deployment", {}).get("deployment_profile_id") for item in results],
        "use_cases": sorted(
            {
                item.get("capability", {}).get("use_case")
                for item in results
                if item.get("capability", {}).get("use_case")
            }
        ),
        "verification_levels": sorted(
            {
                item.get("verification", {}).get("verification_level")
                for item in results
                if item.get("verification", {}).get("verification_level")
            }
        ),
        "comparison_grade_candidates": sorted(
            {
                item.get("verification", {}).get("local_comparison_grade_candidate")
                for item in results
                if item.get("verification", {}).get("local_comparison_grade_candidate")
            }
        ),
        "created_at": manifest.get("created_at"),
        "validation": validation,
        "results": [_brief_payload_result(item) for item in results],
    }


def _brief_payload_result(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "result_id": result.get("result_id"),
        "benchmark_subject_id": result.get("ontology", {}).get("benchmark_subject", {}).get("subject_id"),
        "checkpoint_name": result.get("ontology", {}).get("checkpoint", {}).get("checkpoint_name"),
        "model_family": result.get("ontology", {}).get("model_family", {}).get("family_name"),
        "quantization_label": result.get("ontology", {}).get("quantization", {}).get("quantization_label"),
        "backend_engine": result.get("ontology", {}).get("runtime_binding", {}).get("backend_engine"),
        "deployment_profile_id": result.get("deployment", {}).get("deployment_profile_id"),
        "use_case": result.get("capability", {}).get("use_case"),
        "verification_level": result.get("verification", {}).get("verification_level"),
        "comparison_grade_candidate": result.get("verification", {}).get("local_comparison_grade_candidate"),
        "ttft_p50_ms": result.get("deployment", {}).get("ttft_p50_ms"),
        "decode_tokens_per_second_p50": result.get("deployment", {}).get("decode_tokens_per_second_p50"),
        "capability_score": result.get("capability", {}).get("capability_score"),
        "benchmark_job_cost_usd": result.get("cost", {}).get("benchmark_job_cost_usd"),
    }


def _upload_request(api_url: str, path: str, bundle_dir: str, **tokens: Any) -> Tuple[int, Dict[str, Any]]:
    try:
        return _json_request(api_url, path, method="POST", payload=bundle_payload(bundle_dir),
                             timeout=UPLOAD_TIMEOUT_SECONDS, **tokens)
    except urllib_error.URLError as exc:
        if isinstance(exc.reason, socket.timeout):
            raise BundleUploadTimeoutError(exc.reason) from exc
        raise


def upload_bundle(bundle_dir: str, api_url: str, api_token: str = None) -> Dict[str, Any]:
    """Upload a local bundle to the hosted catalog."""
    status, payload = _upload_request(api_url, "/bundles", bundle_dir, api_token=api_token)
    if status >= 400:
        detail = payload.get("detail") or payload.get("error") or ""
        if isinstance(detail, dict):
            detail = detail.get("message") or str(detail)
        raise RuntimeError("bundle upload failed (HTTP %d): %s" % (status, detail or "no detail"))
    return payload


def upload_run_bundle(bundle_dir: str, api_url: str, run_id: str, run_token: str = None, api_token: str = None) -> Dict[str, Any]:
    """Upload a local bundle through the run-scoped upload route."""
    status, payload = _upload_request(api_url, "/v1/runs/%s/bundle" % run_id, bundle_dir, api_token=api_token, run_token=run_token)
    if status >= 400:
        raise RunBundleUploadError(status)
    return payload


def fetch_run_config(api_url: str, run_config_id: str, api_token: str = None) -> Dict[str, Any]:
    """Fetch one server-issued run config document."""
    _, payload = _json_request(api_url, "/run-configs/" + run_config_id, api_token=api_token)
    return payload


def list_run_configs(api_url: str, api_token: str = None) -> Dict[str, Any]:
    """List server-issued run configs from the hosted catalog."""
    _, payload = _json_request(api_url, "/run-configs", api_token=api_token)
    return payload


def fetch_agent_work_plan(api_url: str, api_token: str = None) -> Dict[str, Any]:
    """Fetch the immutable work plan attached to a paired benchmark agent."""
    status, payload = _json_request(api_url, "/v1/agent/work-plan", api_token=api_token)
    if status >= 400:
        raise RuntimeError("agent work-plan fetch failed (HTTP %d): %s" % (status, _api_error_detail(payload) or "no detail"))
    return payload


def materialize_agent_work_candidate(
    api_url: str,
    *,
    candidate_id: str,
    grant_id: str = None,
    api_token: str = None,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    """Materialize one immutable candidate, retrying transient Hub contention."""
    idempotency_key = "agent-work-%s-%s" % ((grant_id or "grant")[-12:], uuid.uuid4().hex)
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        status, payload = _json_request(
            api_url,
            "/v1/agent/work-plan/%s/materialize" % urllib_parse.quote(candidate_id, safe=""),
            method="POST",
            payload={},
            api_token=api_token,
            idempotency_key=idempotency_key,
        )
        if status < 400:
            return payload
        error = payload.get("error") if isinstance(payload.get("error"), dict) else {}
        if status == 503 and error.get("retryable") is True and attempt + 1 < attempts:
            time.sleep(0.25 * (2 ** attempt))
            continue
        raise RuntimeError(
            "agent work materialization failed (HTTP %d%s): %s"
            % (
                status,
                " %s" % error.get("code") if error.get("code") else "",
                _api_error_detail(payload) or "no detail",
            )
        )
    raise RuntimeError("agent work materialization retry budget exhausted")


def _model_files_of_this_machine(request_payload: Dict[str, Any]) -> List[str]:
    """The fields that name a model or its file by anything else than a repository, a web address without a key, or a plain name."""
    run = request_payload.get("run") or {}
    weights = (request_payload.get("artifacts") or {}).get("quantized_weights") or {}
    model = run.get("model")

    def shareable(name: str, value: Any) -> bool:
        if value is None:
            return True
        if not isinstance(value, str) or not is_plain(value):
            return False
        if name != "artifacts.quantized_weights.filename":
            if name == "run.model" or value == model:  # `owner/name` is a repository here
                return not is_local_model(value)
            if re.match(r"(?:https?|hf)://", value):
                return True
        return not re.search(r"[/\\]", value)  # Runner opens anything else as a file, `folder/name` too

    fields = {"run.model": model, "run.quant_artifact": run.get("quant_artifact"),
              "artifacts.quantized_weights.uri": weights.get("uri"), "artifacts.quantized_weights.filename": weights.get("filename")}
    return [name for name, value in fields.items() if not shareable(name, value)]


def _require_shareable_request(request_payload: Dict[str, Any]) -> None:
    """Refuse a request that names a folder of this machine or holds a private backend option. No message repeats a value."""
    overrides, runtime, run, artifacts = [request_payload.get(name) for name in ("overrides", "runtime", "run", "artifacts")]
    weights = artifacts.get("quantized_weights") if isinstance(artifacts, dict) else None
    for name, section in (("overrides", overrides), ("runtime", runtime), ("run", run), ("artifacts", artifacts),
                          ("artifacts.quantized_weights", weights)):
        if section is not None and not isinstance(section, dict):
            raise PrivateRunConfigError("The run config was not sent. Its `%s` is not a set of named fields." % name)
    selector = (runtime or {}).get("runtime_selector")
    binary = selector.get("binary") if isinstance(selector, dict) else None
    named = ["runtime." + name for name in ("artifact_cache_dir", *HUB_FORBIDDEN_RUNTIME_FIELDS) if (runtime or {}).get(name)]
    if isinstance(binary, dict) and binary.get("path"):
        named.append("runtime.runtime_selector.binary.path")
    if (run or {}).get("output_dir"):
        named.append("run.output_dir")
    if named:
        raise PrivateRunConfigError(
            "The run config was not sent. It names a folder or a program of this machine in %s, and a published config would "
            "pass that on. Leave it out of the config. If a run needs it, give it to `infergrade run` on the machine that runs "
            "it." % ", ".join(named)
        )
    files = _model_files_of_this_machine(request_payload)
    if files:
        raise PrivateRunConfigError(
            "The run config was not sent. It names a model or a file by a path of this machine, or by an address with a key in "
            "it, in %s, and a published config would pass that on. Name a repository (`owner/name`) or a public `https://` or "
            "`hf://` address, and give a file name without folders. To run a local file, use `infergrade run` on the machine "
            "that holds it." % ", ".join(files)
        )
    flags = (overrides or {}).get("backend_flags")
    if flags is None:
        return
    # A mapping or one text would pass a check of its parts and then be sent whole.
    if not isinstance(flags, (list, tuple)) or not all(isinstance(flag, str) for flag in flags):
        raise PrivateRunConfigError("The run config was not sent. Its backend options are not a list of texts.")
    shown = shown_backend_flags(list(flags))
    if shown != list(flags) or any(WITHHELD in flag for flag in flags):  # the second: copied from an uploaded result
        raise PrivateRunConfigError(
            "The run config was not sent. Its backend options hold a key, a file, an address or a name, or an option that "
            "Runner does not know, and a published config would pass that on. [redacted] marks each one: %s. Leave those "
            "options out of the config. If a run needs them, give them to `infergrade run --backend-flags` on the machine "
            "that runs it." % " ".join(map(str, shown))
        )


def publish_run_config(
    api_url: str,
    request_payload: Dict[str, Any],
    name: str,
    description: str = None,
    created_by: str = None,
    api_token: str = None,
) -> Dict[str, Any]:
    """Publish a run config derived from a local request payload.

    Backend options that may hold something private, and folders and model files of this machine, are refused and not
    replaced: a config with a placeholder in it would run with that placeholder.
    """
    _require_shareable_request(request_payload)
    payload = build_run_config_document(
        request_payload=request_payload,
        name=name,
        description=description,
        created_by=created_by,
    )
    _, response = _json_request(api_url, "/run-configs", method="POST", payload=payload, api_token=api_token)
    return response


CLAIM_REQUEST_TIMEOUT_SECONDS = 30.0
# Socket inactivity limits. Completion can perform more work than a status read.
COMPLETION_TIMEOUT_SECONDS = 120.0
COMPLETION_READBACK_TIMEOUT_SECONDS = 15.0


def claim_run_job(
    api_url: str,
    worker_id: str,
    execution_mode: str,
    api_token: str = None,
    run_token: str = None,
    run_id: str = None,
    run_config_id: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    hostname: str = None,
) -> Dict[str, Any]:
    """Claim the next awaiting run job for a worker."""
    _, payload = _json_request(
        api_url,
        "/v1/runs/claim",
        method="POST",
        timeout=CLAIM_REQUEST_TIMEOUT_SECONDS,
        payload={
            "worker_id": worker_id,
            "execution_mode": execution_mode,
            "run_id": run_id,
            "run_config_id": run_config_id,
            "provider_id": provider_id,
            "instance_type_id": instance_type_id,
            "hostname": hostname,
        },
        api_token=api_token,
        run_token=run_token,
    )
    return payload


class DeviceAuthorizationUnavailable(RuntimeError):
    """The Hub has not implemented device authorization; legacy pairing is usable."""


def authorize_runner_device(api_url: str, details: Dict[str, Any], on_issued=None) -> Dict[str, Any]:
    """Authorize a headless machine without displaying or accepting a device secret.

    Only a missing endpoint permits fallback. Denial, expiry, and network errors
    never silently switch authorization flows. Polling follows the Hub interval.
    """
    status, issued = _json_request(api_url, "/api/runner/device-codes", method="POST", timeout=30, auth_headers={}, payload={
        "label": details.get("label"), "hostname": details.get("hostname"),
        "preferred_execution_mode": details.get("execution_mode"),
        "environment": details.get("environment") or {},
    })
    if status in (404, 501):
        raise DeviceAuthorizationUnavailable("Hub device authorization is unavailable.")
    if status >= 400:
        raise RuntimeError("Unable to start device authorization (HTTP %d)." % status)
    try:
        if not isinstance(issued, dict):
            raise ValueError("Invalid response object.")
        device_code = issued["device_code"]
        user_code = issued["user_code"]
        verification_uri = issued["verification_uri"]
        expires_in = issued["expires_in"]
        interval = issued["interval"]
        if (not isinstance(device_code, str) or len(device_code) < 32
                or not isinstance(user_code, str) or not re.fullmatch(r"[A-Z2-9]{4}-[A-Z2-9]{4}", user_code)
                or isinstance(expires_in, bool) or not isinstance(expires_in, int) or not 1 <= expires_in <= 600
                or isinstance(interval, bool) or not isinstance(interval, int) or not 1 <= interval <= 60):
            raise ValueError("Invalid device authorization response.")
        require_secure_api_url(verification_uri)
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("Hub returned an invalid device authorization response.") from None
    deadline = time.monotonic() + expires_in
    if on_issued:
        on_issued({"user_code": user_code, "verification_uri": verification_uri,
                   "expires_in": expires_in, "interval": interval})
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= interval:
            raise RuntimeError("Device code expired. Run `infergrade pair` again.")
        time.sleep(interval)
        status, response = _json_request(api_url, "/api/runner/device-codes/token", method="POST", auth_headers={},
                                         payload={"device_code": device_code}, timeout=min(30, max(1, deadline - time.monotonic())))
        if status < 400:
            profile = response.get("runner_profile") if isinstance(response, dict) else None
            if (not isinstance(profile, dict) or any(
                    not isinstance(profile.get(key), str) or not profile[key].strip()
                    for key in ("api_url", "runner_id", "access_token"))):
                raise RuntimeError("Hub device authorization returned an invalid runner profile.")
            try:
                require_secure_api_url(profile["api_url"])
            except (InsecureApiUrlError, ValueError):
                raise RuntimeError("Hub device authorization returned an insecure runner profile.") from None
            return response
        code = _api_error_code(response)
        if status == 429 or code == "slow_down":
            interval = min(60, interval + 5)
        elif code == "authorization_pending":
            continue
        elif code == "access_denied":
            raise RuntimeError("Device connection denied. Run `infergrade pair` to try again.")
        elif code in ("expired_token", "invalid_grant"):
            raise RuntimeError("Device code expired or already used. Run `infergrade pair` again.")
        else:
            raise RuntimeError("Device authorization failed (HTTP %d)." % status)


def redeem_runner_pairing(
    api_url: str,
    pair_code: str,
    label: str = None,
    hostname: str = None,
    execution_mode: str = None,
    environment: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Redeem a one-time runner pairing code for a long-lived runner token."""
    status, payload = _json_request(
        api_url,
        "/v1/runner-pairings/redeem",
        method="POST",
        auth_headers={},  # the code is the credential. An earlier pairing's token has no business at a new Hub
        payload={
            "pair_code": pair_code,
            "label": label,
            "hostname": hostname,
            "preferred_execution_mode": execution_mode,
            "environment": environment or {},
        },
    )
    if status >= 400:
        detail = _api_error_detail(payload)
        code = _api_error_code(payload)
        code_text = " (%s)" % code if code else ""
        raise RuntimeError("runner pairing failed%s: HTTP %d: %s" % (code_text, status, detail or "no detail"))
    return payload


def _api_error_detail(payload: Dict[str, Any]) -> str:
    """Extract a useful API error message from common Hub error envelopes."""
    detail = payload.get("detail")
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg") or item.get("message") or item) if isinstance(item, dict) else str(item) for item in detail)
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error.get("detail") or error)
    if isinstance(error, str):
        return error
    return ""


def _api_error_code(payload: Dict[str, Any]) -> str:
    """Extract a stable API error code from common Hub error envelopes."""
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("code") or "").strip()
    if isinstance(error, str):
        return error.strip()
    return ""


def heartbeat_run_job(
    api_url: str,
    run_id: str,
    worker_id: str,
    stage: str = None,
    detail: str = None,
    message: str = None,
    progress_percent: float = None,
    lifecycle_timing: Dict[str, Any] = None,
    api_token: str = None,
    run_token: str = None,
) -> Dict[str, Any]:
    """Send a worker heartbeat for a running job."""
    request_payload = {
        "worker_id": worker_id,
        "stage": stage,
        "detail": detail,
        "message": message,
        "progress_percent": progress_percent,
    }
    if lifecycle_timing is not None:
        request_payload["lifecycle_timing"] = lifecycle_timing
    _, payload = _json_request(
        api_url,
        "/v1/runs/%s/heartbeat" % run_id,
        method="POST",
        payload=request_payload,
        api_token=api_token,
        run_token=run_token,
    )
    return payload


def run_claim_held(
    api_url: str, run_id: str, worker_id: str, *, message: str, api_token: str = None, run_token: str = None
) -> Optional[bool]:
    """Send a heartbeat for a job that waits.

    True: Hub confirmed that this worker holds this run. False: Hub refused, or names another worker. None: no clear answer.
    """
    try:
        status, payload = _json_request(
            api_url,
            "/v1/runs/%s/heartbeat" % run_id,
            method="POST",
            payload={"worker_id": worker_id, "stage": "waiting_for_benchmark", "message": message},
            api_token=api_token,
            run_token=run_token,
            timeout=30,
        )
    except InterruptedError:
        raise
    except (OSError, HTTPException, UnicodeDecodeError) as exc:
        if isinstance(exc, urllib_error.URLError) and isinstance(exc.reason, InterruptedError):
            raise exc.reason from None
        return None
    if 400 <= status < 500 and status not in (408, 425, 429):
        return False
    run = payload.get("run") if isinstance(payload, dict) else None
    if not 200 <= status < 300 or not isinstance(run, dict) or run.get("run_id") != run_id:
        return None
    if run.get("status") != "running":
        return False if isinstance(run.get("status"), str) else None
    worker = run.get("worker")
    owner = worker.get("worker_id") if isinstance(worker, dict) else None
    if not isinstance(owner, str) or not owner:  # Hub always names the owner of a running job
        return None
    return owner == worker_id


def _completed_run(status: int, payload: Any, run_id: str, bundle_id: str) -> bool:
    run = payload.get("run") if isinstance(payload, dict) else None
    return (200 <= status < 300 and isinstance(run, dict) and run.get("status") == "completed"
            and run.get("run_id") == run_id and run.get("bundle_id") == bundle_id)


def _completion_cancelled(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    run = payload.get("run")
    if isinstance(run, dict) and run.get("status") in ("cancelled", "canceled"):
        return True
    code = _api_error_code(payload)
    # The current Hub uses one 409 code for all terminal states.
    return code in ("run_cancelled", "run_canceled") or (
        code == "run_not_completable" and _api_error_detail(payload) == "run cannot be completed from status cancelled"
    )


def complete_run_job(
    api_url: str,
    run_id: str,
    worker_id: str,
    bundle_id: str,
    upload: Dict[str, Any] = None,
    lifecycle_timing: Dict[str, Any] = None,
    api_token: str = None,
    run_token: str = None,
) -> Dict[str, Any]:
    """Report completion once and reconcile ambiguous acknowledgements with one read."""
    if not all(isinstance(value, str) and value.strip() for value in (run_id, bundle_id)):
        raise RunnerConnectionError("Completion requires a run and bundle identifier.")
    request_payload = {
        "worker_id": worker_id,
        "bundle_id": bundle_id,
        "upload": upload,
    }
    if lifecycle_timing is not None:
        request_payload["lifecycle_timing"] = lifecycle_timing
    # Both requests must target this Hub and use exactly the same authority,
    # even if the local profile changes while completion is in flight.
    path = "/v1/runs/" + urllib_parse.quote(run_id, safe="")
    auth = _request_headers(api_token=api_token, run_token=run_token, api_url=api_url)

    def request(suffix, **options):
        try:
            return _json_request(
                api_url, path + suffix, auth_headers=auth, follow_redirects=False, **options
            )
        except InterruptedError:
            raise
        except (OSError, HTTPException, UnicodeDecodeError) as exc:
            if isinstance(exc, urllib_error.URLError) and isinstance(exc.reason, InterruptedError):
                raise exc.reason from None
            # A transport error gives no confirmation of what Hub persisted.
            return None, {}

    status, payload = request(
        "/complete", method="POST", payload=request_payload, timeout=COMPLETION_TIMEOUT_SECONDS
    )
    if status is not None:
        if _completion_cancelled(payload) or not (200 <= status < 300 or status == 409 or 500 <= status < 600):
            raise RunnerConnectionError("Completion could not be confirmed (status %d)." % status)
        if _completed_run(status, payload, run_id, bundle_id):
            return payload

    # Never repeat the write. The persisted run alone cannot attest to publication.
    status, payload = request("", timeout=COMPLETION_READBACK_TIMEOUT_SECONDS)
    if status is not None and _completed_run(status, payload, run_id, bundle_id) and not _completion_cancelled(payload):
        return {"run": payload["run"]}
    raise RunnerConnectionError("Completion could not be confirmed for the requested run and bundle.")


def fail_run_job(
    api_url: str,
    run_id: str,
    worker_id: str,
    message: str,
    error_code: str = None,
    recovery: Any = None,
    details: Dict[str, Any] = None,
    api_token: str = None,
    run_token: str = None,
) -> Dict[str, Any]:
    """Mark a run job as failed."""
    _, payload = _json_request(
        api_url,
        "/v1/runs/%s/fail" % run_id,
        method="POST",
        payload={
            "worker_id": worker_id,
            "message": message,
            "error_code": error_code,
            "recovery": recovery,
            "details": details,
        },
        api_token=api_token,
        run_token=run_token,
    )
    return payload


def get_run_job(api_url: str, run_id: str, api_token: str = None) -> Dict[str, Any]:
    """Fetch one persisted run job."""
    _, payload = _json_request(api_url, "/v1/runs/%s" % run_id, api_token=api_token)
    return payload


def list_run_jobs(api_url: str, api_token: str = None, **params: Any) -> Dict[str, Any]:
    """List run jobs from the API."""
    _, payload = _json_request(api_url, "/v1/runs", params=params, api_token=api_token)
    return payload


def register_runner(
    api_url: str,
    runner_id: str,
    execution_modes: Any,
    api_token: str = None,
    status: str = None,
    label: str = None,
    runner_kind: str = None,
    hostname: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    capabilities: Dict[str, Any] = None,
    version: str = None,
    environment: Dict[str, Any] = None,
    contract: Dict[str, Any] = None,
    diagnostics: Dict[str, Any] = None,
    metadata: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Register a long-lived runner with the Hub."""
    try:
        status, payload = _json_request(
            api_url,
            "/v1/runners/register",
            method="POST",
            payload={
                "runner_id": runner_id,
                "execution_modes": list(execution_modes or []),
                "status": status,
                "label": label,
                "runner_kind": runner_kind,
                "hostname": hostname,
                "provider_id": provider_id,
                "instance_type_id": instance_type_id,
                "capabilities": capabilities or {},
                "version": version,
                "environment": environment or {},
                "contract": contract or {},
                "diagnostics": diagnostics or {},
                **({"metadata": metadata} if metadata is not None else {}),
            },
            api_token=api_token,
        )
    except urllib_error.URLError as exc:
        raise RunnerConnectionError(
            "Runner registration could not reach Hub: %s" % _bounded_runner_control_detail(exc)
        ) from None
    return _require_runner_control_response(
        status,
        payload,
        runner_id=runner_id,
        operation="registration",
    )


def heartbeat_runner(
    api_url: str,
    runner_id: str,
    api_token: str = None,
    status: str = None,
    current_run_id: str = None,
    hostname: str = None,
    provider_id: str = None,
    instance_type_id: str = None,
    metadata: Dict[str, Any] = None,
    environment: Dict[str, Any] = None,
    contract: Dict[str, Any] = None,
    diagnostics: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Send a runner readiness heartbeat to the Hub."""
    try:
        status, payload = _json_request(
            api_url,
            "/v1/runners/%s/heartbeat" % runner_id,
            method="POST",
            payload={
                "status": status,
                "current_run_id": current_run_id,
                "hostname": hostname,
                "provider_id": provider_id,
                "instance_type_id": instance_type_id,
                "metadata": metadata or {},
                "environment": environment or {},
                "contract": contract or {},
                "diagnostics": diagnostics or {},
            },
            api_token=api_token,
        )
    except urllib_error.URLError as exc:
        raise RunnerConnectionError(
            "Runner readiness heartbeat could not reach Hub: %s" % _bounded_runner_control_detail(exc)
        ) from None
    return _require_runner_control_response(
        status,
        payload,
        runner_id=runner_id,
        operation="readiness heartbeat",
    )


def _require_runner_control_response(
    status: int,
    payload: Dict[str, Any],
    *,
    runner_id: str,
    operation: str,
) -> Dict[str, Any]:
    """Fail closed unless Hub acknowledges the exact runner identity."""
    runner = payload.get("runner") if isinstance(payload, dict) else None
    returned_runner_id = str((runner or {}).get("runner_id") or "").strip()
    if 200 <= status < 300 and isinstance(runner, dict) and returned_runner_id == runner_id:
        return payload

    if status >= 400:
        detail = _api_error_detail(payload) if isinstance(payload, dict) else ""
        code = _api_error_code(payload) if isinstance(payload, dict) else ""
        reason = "HTTP %d%s: %s" % (
            status,
            " (%s)" % code if code else "",
            _bounded_runner_control_detail(detail),
        )
    elif isinstance(runner, dict) and returned_runner_id:
        reason = "Hub acknowledged a different runner identity"
    else:
        reason = "Hub response did not include the acknowledged runner"
    recovery = ""
    if "bound to another runner" in reason.lower():
        recovery = " Omit --worker-id to use the paired Runner identity, or re-pair this Runner."
    raise RunnerConnectionError(
        "Runner %s rejected by Hub: %s.%s"
        % (operation, reason.rstrip("."), recovery)
    )


def _bounded_runner_control_detail(value: str) -> str:
    """Keep Hub readiness failures single-line and safe for CLI output."""
    detail = re.sub(r"\s+", " ", str(value or "no detail")).strip()
    secret_patterns = (
        (r"\bqbhr_[^\s\"']+", "qbhr_[redacted]"),
        (r"\bigrt_[^\s\"']+", "igrt_[redacted]"),
        (r"\bigrp_[^\s\"']+", "igrp_[redacted]"),
        (r"\bIGRP-[A-Za-z0-9-]+", "IGRP-[redacted]"),
        (r"\bBearer\s+[^\s\"']+", "Bearer [redacted]"),
        (
            r"([?&](?:token|signature|signed|x-amz-signature|x-goog-signature)=)[^&\s\"']+",
            r"\1[redacted]",
        ),
    )
    for pattern, replacement in secret_patterns:
        detail = re.sub(pattern, replacement, detail, flags=re.IGNORECASE)
    if len(detail) > 180:
        detail = detail[:177].rstrip() + "..."
    return detail or "no detail"
