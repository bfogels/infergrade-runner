"""Artifact resolution helpers for local, cached, and remote quantized files."""

import json
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Optional
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from infergrade.artifact_address import clean_error, cleaned, credentials_in, download_address, require_fetchable, shown_address
from infergrade.cache_control import cache_read_lease, process_lock, record_install, touch_managed
from infergrade.cache_budget import download_budget
from infergrade.models import RunRequest
from infergrade.tls import verified_https_context
from infergrade.utils import ensure_dir, stable_hash


DEFAULT_MIN_ARTIFACT_CACHE_FREE_GB = 5.0
DEFAULT_PARTIAL_ARTIFACT_MIN_AGE_SECONDS = 3600
PARTIAL_ARTIFACT_PREFIX = "infergrade-artifact-"
PARTIAL_ARTIFACT_SUFFIX = ".tmp"


@dataclass
class ResolvedArtifact:
    """Describe the concrete artifact file used for a benchmark run."""

    original_uri: str
    resolved_path: str
    sha256: Optional[str]
    filename: str
    cache_hit: bool
    source_kind: str
    cache_dir: Optional[str]
    download_url: Optional[str]
    size_bytes: Optional[int]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-friendly receipt for bundle provenance."""
        return {
            "original_uri": shown_address(self.original_uri),
            "resolved_path": self.resolved_path,
            "sha256": self.sha256,
            "filename": self.filename,
            "cache_hit": self.cache_hit,
            "source_kind": self.source_kind,
            "cache_dir": self.cache_dir,
            "download_url": shown_address(self.download_url),
            "size_bytes": self.size_bytes,
        }


@cache_read_lease
def resolve_quant_artifact(request: RunRequest) -> Optional[ResolvedArtifact]:
    """Resolve the quantized weights for a run, downloading them when needed."""
    if not request.quant_artifact:
        return None
    artifact = download_address(request)
    require_fetchable(artifact)
    expected_size_bytes = _expected_artifact_size_bytes(request.quant_artifact_download_size_bytes)
    if _is_local_artifact_reference(artifact):
        local_path = _normalize_local_path(artifact)
        if not os.path.isfile(local_path):
            raise ValueError("Quant artifact does not exist: %s" % request.quant_artifact)
        _verify_expected_size(local_path, os.path.getsize(local_path), expected_size_bytes)
        sha256 = compute_file_sha256(local_path)
        _verify_expected_sha256(local_path, sha256, request.quant_artifact_sha256)
        return ResolvedArtifact(
            original_uri=artifact,
            resolved_path=local_path,
            sha256=sha256,
            filename=_safe_artifact_filename(request.quant_artifact_filename)
            or os.path.basename(local_path),
            cache_hit=False,
            source_kind="local_file",
            cache_dir=None,
            download_url=None,
            size_bytes=os.path.getsize(local_path),
        )

    resolved_artifact_uri = artifact
    _require_secure_remote_artifact(resolved_artifact_uri, request.quant_artifact_sha256)
    download_url = artifact_to_download_url(resolved_artifact_uri, revision=request.quant_artifact_revision)
    cache_dir = _normalized_cache_dir(request.quant_artifact_cache_dir or default_artifact_cache_dir())
    ensure_dir(cache_dir)
    filename = _safe_artifact_filename(request.quant_artifact_filename) or _infer_filename(resolved_artifact_uri)
    cache_revision = _artifact_cache_revision(resolved_artifact_uri, request.quant_artifact_revision)
    cache_path = _cache_path(
        cache_dir,
        resolved_artifact_uri,
        filename,
        request.quant_artifact_sha256,
        revision=cache_revision,
    )
    cached_path = _existing_cache_path(
        cache_path,
        _cache_path(cache_dir, resolved_artifact_uri, filename, None, revision=cache_revision)
        if request.quant_artifact_sha256
        else None,
    )
    def cached_receipt(cached_path):
        _verify_expected_size(cached_path, os.path.getsize(cached_path), expected_size_bytes)
        cached_sha = compute_file_sha256(cached_path)
        _verify_expected_sha256(cached_path, cached_sha, request.quant_artifact_sha256)
        touch_managed(cache_dir, cached_path)
        return ResolvedArtifact(
            original_uri=resolved_artifact_uri,
            resolved_path=cached_path,
            sha256=cached_sha,
            filename=os.path.basename(cached_path),
            cache_hit=True,
            source_kind="cache",
            cache_dir=cache_dir,
            download_url=download_url,
            size_bytes=os.path.getsize(cached_path),
        )

    if cached_path:
        return cached_receipt(cached_path)

    alternate = _cache_path(cache_dir, resolved_artifact_uri, filename, None, revision=cache_revision) if request.quant_artifact_sha256 else None
    with download_budget(cache_dir, expected_size_bytes, (cache_path, alternate)) as winner:
        if winner is not None:
            return cached_receipt(winner)
        required_free_bytes = min_artifact_cache_free_bytes() + (expected_size_bytes or 0)
        ensure_min_free_space(cache_dir, required_free_bytes, "artifact cache plus authorized artifact")
        tmp_fd, tmp_path = tempfile.mkstemp(prefix="infergrade-artifact-", suffix=".tmp", dir=cache_dir)
        os.close(tmp_fd)
        try:
            try:
                _download_remote_artifact(
                    download_url,
                    tmp_path,
                    **({"expected_size_bytes": expected_size_bytes} if expected_size_bytes is not None else {}),
                )
            except Exception as exc:
                if _is_huggingface_not_found(exc) and resolved_artifact_uri.startswith("hf://"):
                    canonical_artifact_uri = canonicalize_hf_artifact_reference(resolved_artifact_uri)
                    if canonical_artifact_uri != resolved_artifact_uri:
                        resolved_artifact_uri = canonical_artifact_uri
                        download_url = artifact_to_download_url(resolved_artifact_uri, revision=request.quant_artifact_revision)
                        filename = _safe_artifact_filename(request.quant_artifact_filename) or _infer_filename(resolved_artifact_uri)
                        cache_revision = _artifact_cache_revision(
                            resolved_artifact_uri,
                            request.quant_artifact_revision,
                        )
                        cache_path = _cache_path(
                            cache_dir,
                            resolved_artifact_uri,
                            filename,
                            request.quant_artifact_sha256,
                            revision=cache_revision,
                        )
                        _download_remote_artifact(
                            download_url,
                            tmp_path,
                            **({"expected_size_bytes": expected_size_bytes} if expected_size_bytes is not None else {}),
                        )
                    else:
                        raise
                else:
                    raise
            sha256 = compute_file_sha256(tmp_path)
            _verify_expected_size(tmp_path, os.path.getsize(tmp_path), expected_size_bytes)
            _verify_expected_sha256(tmp_path, sha256, request.quant_artifact_sha256)
            cache_was_installed = _install_cache_file_without_overwrite(tmp_path, cache_path)
            if cache_was_installed:
                record_install(cache_dir, cache_path, sha256)
            if not cache_was_installed:
                _verify_expected_size(cache_path, os.path.getsize(cache_path), expected_size_bytes)
                sha256 = compute_file_sha256(cache_path)
                _verify_expected_sha256(cache_path, sha256, request.quant_artifact_sha256)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    return ResolvedArtifact(
        original_uri=resolved_artifact_uri,
        resolved_path=cache_path,
        sha256=sha256,
        filename=os.path.basename(cache_path),
        cache_hit=not cache_was_installed,
        source_kind="cache" if not cache_was_installed else "download",
        cache_dir=cache_dir,
        download_url=download_url,
        size_bytes=os.path.getsize(cache_path),
    )


def default_artifact_cache_dir() -> str:
    """Return the default on-disk cache directory for downloaded artifacts."""
    home = os.path.expanduser("~")
    return os.path.join(home, ".cache", "infergrade", "artifacts")


def min_artifact_cache_free_bytes() -> int:
    """Return the configured minimum free bytes required for artifact downloads."""
    return _env_gb_to_bytes("INFERGRADE_MIN_ARTIFACT_CACHE_FREE_GB", DEFAULT_MIN_ARTIFACT_CACHE_FREE_GB)


def artifact_cache_status(cache_dir: Optional[str] = None) -> Dict[str, object]:
    """Return size, partial-file, and free-space details for the artifact cache."""
    path = _normalized_cache_dir(cache_dir or default_artifact_cache_dir())
    files = _artifact_cache_files(path)
    partial_files = [item for item in files if _is_partial_artifact_path(item["path"])]
    artifact_files = [item for item in files if not _is_partial_artifact_path(item["path"])]
    disk_path = _existing_disk_usage_path(path)
    free_bytes = shutil.disk_usage(disk_path).free
    min_free_bytes = min_artifact_cache_free_bytes()
    return {
        "cache_dir": path,
        "exists": os.path.isdir(path),
        "artifact_count": len(artifact_files),
        "artifact_bytes": sum(int(item["size_bytes"]) for item in artifact_files),
        "partial_count": len(partial_files),
        "partial_bytes": sum(int(item["size_bytes"]) for item in partial_files),
        "total_count": len(files),
        "total_bytes": sum(int(item["size_bytes"]) for item in files),
        "free_bytes": free_bytes,
        "free_gb": _bytes_to_gb(free_bytes),
        "min_required_free_bytes": min_free_bytes,
        "min_required_free_gb": _bytes_to_gb(min_free_bytes),
    }


def prune_partial_artifacts(
    cache_dir: Optional[str] = None,
    dry_run: bool = False,
    min_age_seconds: int = DEFAULT_PARTIAL_ARTIFACT_MIN_AGE_SECONDS,
) -> Dict[str, object]:
    """Explicit legacy partial cleanup, fenced against current Runner readers."""
    path = _normalized_cache_dir(cache_dir or default_artifact_cache_dir())
    with process_lock(path, shared=False, blocking=False):
        return _prune_partial_artifacts_unlocked(path, dry_run, min_age_seconds)


def _prune_partial_artifacts_unlocked(
    cache_dir: Optional[str] = None,
    dry_run: bool = False,
    min_age_seconds: int = DEFAULT_PARTIAL_ARTIFACT_MIN_AGE_SECONDS,
) -> Dict[str, object]:
    """Remove stale incomplete temp files from the cache, leaving active downloads intact."""
    path = _normalized_cache_dir(cache_dir or default_artifact_cache_dir())
    now = time.time()
    partial_files = [
        item
        for item in _artifact_cache_files(path)
        if _is_partial_artifact_path(item["path"]) and _is_stale_partial_artifact(item, now, min_age_seconds)
    ]
    removed: List[Dict[str, object]] = []
    for item in partial_files:
        if not dry_run:
            try:
                os.unlink(item["path"])
            except FileNotFoundError:
                continue
        removed.append(item)
    return {
        "cache_dir": path,
        "dry_run": dry_run,
        "min_age_seconds": max(0, int(min_age_seconds)),
        "removed_count": len(removed),
        "removed_bytes": sum(int(item["size_bytes"]) for item in removed),
        "removed": removed,
        "status": artifact_cache_status(path),
    }


def ensure_min_free_space(path: str, min_free_bytes: int, context: str) -> None:
    """Raise when a directory has less free disk space than the configured floor."""
    if min_free_bytes <= 0:
        return
    expanded = _normalized_cache_dir(path)
    free_bytes = shutil.disk_usage(_existing_disk_usage_path(expanded)).free
    if free_bytes >= min_free_bytes:
        return
    raise RuntimeError(
        "insufficient free disk space for %s: %.2f GB free, %.2f GB required at %s"
        % (context, _bytes_to_gb(free_bytes), _bytes_to_gb(min_free_bytes), expanded)
    )


def _normalized_cache_dir(path: str) -> str:
    """Expand user-relative cache paths before resolving them to absolute paths."""
    return os.path.abspath(os.path.expanduser(path))


def _env_gb_to_bytes(name: str, default_gb: float) -> int:
    """Parse an environment variable expressed in GiB into bytes."""
    raw_value = os.environ.get(name)
    if raw_value is None or str(raw_value).strip() == "":
        gb_value = default_gb
    else:
        try:
            gb_value = float(str(raw_value).strip())
        except ValueError:
            gb_value = default_gb
    return max(0, int(gb_value * (1024 ** 3)))


def _bytes_to_gb(value: int) -> float:
    """Return a two-decimal GiB value for human-facing diagnostics."""
    return round(float(value) / float(1024 ** 3), 2)


def _existing_disk_usage_path(path: str) -> str:
    """Return the nearest existing path suitable for shutil.disk_usage."""
    candidate = os.path.abspath(os.path.expanduser(path))
    while candidate and not os.path.exists(candidate):
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
    return candidate or os.path.abspath(os.sep)


def _artifact_cache_files(path: str) -> List[Dict[str, object]]:
    """Return top-level cache files with sizes for status and pruning."""
    if not os.path.isdir(path):
        return []
    files: List[Dict[str, object]] = []
    for name in sorted(os.listdir(path)):
        file_path = os.path.join(path, name)
        if not os.path.isfile(file_path):
            continue
        try:
            size_bytes = os.path.getsize(file_path)
            mtime = os.path.getmtime(file_path)
        except OSError:
            continue
        files.append({"path": file_path, "name": name, "size_bytes": size_bytes, "mtime": mtime})
    return files


def _is_stale_partial_artifact(item: Dict[str, object], now: float, min_age_seconds: int) -> bool:
    """Return whether a temp artifact is old enough to treat as interrupted."""
    try:
        age_seconds = now - float(item.get("mtime") or now)
    except (TypeError, ValueError):
        age_seconds = 0
    return age_seconds >= max(0, int(min_age_seconds))


def _is_partial_artifact_path(path: str) -> bool:
    """Return whether a path looks like an interrupted artifact temp download."""
    name = os.path.basename(path)
    return name.startswith(PARTIAL_ARTIFACT_PREFIX) and name.endswith(PARTIAL_ARTIFACT_SUFFIX)


def compute_file_sha256(path: str) -> str:
    """Compute a SHA256 digest for a local file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def artifact_to_download_url(uri: str, revision: Optional[str] = None) -> str:
    """Translate a supported artifact reference into a concrete download URL."""
    require_fetchable(uri)
    if uri.startswith("hf://"):
        without_scheme = uri[len("hf://") :].strip("/")
        parts = without_scheme.split("/")
        if len(parts) < 3:
            raise ValueError("hf:// artifact references must include repo and file path: %s" % uri)
        repo_id = "/".join(parts[:2])
        file_path = "/".join(parts[2:])
        resolved_revision = revision or "main"
        return "https://huggingface.co/%s/resolve/%s/%s" % (
            repo_id,
            urllib_parse.quote(resolved_revision, safe=""),
            urllib_parse.quote(file_path, safe="/"),
        )
    if uri.startswith("http://") or uri.startswith("https://"):
        return uri
    raise ValueError("Unsupported remote artifact reference: %s" % shown_address(uri))


def canonicalize_hf_artifact_reference(uri: str) -> str:
    """Return an hf:// URI rewritten to the exact Hub sibling path when possible."""
    repo_id, file_path = _parse_hf_artifact_reference(uri)
    siblings = _fetch_huggingface_siblings(repo_id)
    if file_path in siblings:
        return uri
    lookup = {path.lower(): path for path in siblings}
    corrected = lookup.get(file_path.lower())
    if not corrected:
        return uri
    return "hf://%s/%s" % (repo_id, corrected)


def _download_remote_artifact(
    download_url: str,
    destination_path: str,
    expected_size_bytes: Optional[int] = None,
) -> None:
    """Download a remote artifact, falling back to curl when stdlib transport fails."""
    try:
        with open_artifact_request(
            _request_for_url(download_url), context=verified_https_context(download_url)
        ) as response, open(destination_path, "wb") as handle:
            content_length = response.headers.get("Content-Length") if getattr(response, "headers", None) else None
            if expected_size_bytes is not None and content_length is not None:
                try:
                    declared_size = int(content_length)
                except (TypeError, ValueError):
                    declared_size = None
                if declared_size is not None and declared_size != expected_size_bytes:
                    raise RuntimeError(
                        "artifact download size header mismatch: expected %d bytes, server declared %d bytes"
                        % (expected_size_bytes, declared_size)
                    )
            copied = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                if expected_size_bytes is not None and copied > expected_size_bytes:
                    raise RuntimeError(
                        "artifact download exceeded authorized size: expected %d bytes" % expected_size_bytes
                    )
                handle.write(chunk)
        return
    except Exception as exc:
        if not _should_fallback_to_curl(exc):
            clean_error(exc, download_credentials(download_url))  # it can quote an address, which can carry a key
            raise
    _download_with_curl(download_url, destination_path, expected_size_bytes=expected_size_bytes)


def _should_fallback_to_curl(exc: Exception) -> bool:
    """Return whether curl is likely to succeed where urllib failed."""
    if shutil.which("curl") is None:
        return False
    if isinstance(exc, urllib_error.URLError):
        return True
    return False


# curl's --proto / --proto-redir accept a list of permitted protocols with a
# leading "=" meaning "replace the default list". "=https" forbids cleartext
# http even if a 30x redirect tries to downgrade us mid-transfer.
_CURL_HTTPS_ONLY = ["--proto", "=https", "--proto-redir", "=https"]


def _download_with_curl(
    download_url: str,
    destination_path: str,
    expected_size_bytes: Optional[int] = None,
) -> None:
    """Use curl as a pragmatic fallback for artifact downloads."""
    if expected_size_bytes is not None:
        _download_with_bounded_curl(download_url, destination_path, expected_size_bytes)
        return
    completed = subprocess.run(
        ["curl", "--disable", "-L", "--fail"] + _CURL_HTTPS_ONLY + ["-K", "-", "-o", destination_path],
        input=_curl_config(download_url),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            "curl failed while downloading %s: %s" % (shown_address(download_url), cleaned(message, download_credentials(download_url)) or "unknown error")
        )


def _download_with_bounded_curl(download_url: str, destination_path: str, expected_size_bytes: int) -> None:
    """Stream curl output through Runner so the byte cap does not depend on curl version."""
    config = _curl_config(download_url).encode("utf-8")
    process = subprocess.Popen(
        ["curl", "--disable", "-L", "--fail", "--silent", "--show-error"] + _CURL_HTTPS_ONLY + ["-K", "-"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    copied = 0
    try:
        try:
            with process.stdin:
                process.stdin.write(config)
        except BrokenPipeError:
            pass  # curl ended before it read this: its exit code and its own words below say why
        with open(destination_path, "wb") as handle:
            while True:
                chunk = process.stdout.read(1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > expected_size_bytes:
                    process.terminate()
                    process.wait(timeout=5.0)
                    raise RuntimeError(
                        "artifact curl download exceeded authorized size: expected %d bytes"
                        % expected_size_bytes
                    )
                handle.write(chunk)
        returncode = process.wait()
        stderr = process.stderr.read().decode("utf-8", errors="replace").strip()
        if returncode != 0:
            raise RuntimeError(
                "curl failed while downloading %s: %s"
                % (shown_address(download_url), cleaned(stderr, download_credentials(download_url)) or "unknown error")
            )
        _verify_expected_size(destination_path, copied, expected_size_bytes)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2.0)


def _expected_artifact_size_bytes(value: Optional[int]) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("artifact download_size_bytes must be a positive integer")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("artifact download_size_bytes must be a positive integer") from exc
    if normalized <= 0 or str(value).strip() != str(normalized):
        raise ValueError("artifact download_size_bytes must be a positive integer")
    return normalized


def _verify_expected_size(path: str, actual_size: int, expected_size: Optional[int]) -> None:
    if expected_size is None:
        return
    if actual_size != expected_size:
        raise ValueError(
            "Quant artifact size mismatch for %s: expected %d bytes, got %d bytes"
            % (path, expected_size, actual_size)
        )


def _fetch_huggingface_siblings(repo_id: str) -> list:
    """Fetch sibling filenames for a Hugging Face model, using curl when needed."""
    url = "https://huggingface.co/api/models/%s" % urllib_parse.quote(repo_id, safe="/")
    try:
        with open_artifact_request(_request_for_url(url), context=verified_https_context(url)) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        if not _should_fallback_to_curl(exc):
            clean_error(exc, download_credentials(url))
            raise
        payload = _fetch_json_with_curl(url)
    return [item.get("rfilename") for item in payload.get("siblings", []) if item.get("rfilename")]


def _fetch_json_with_curl(url: str) -> Dict[str, object]:
    """Fetch JSON via curl as a pragmatic fallback on local Python SSL issues."""
    completed = subprocess.run(
        ["curl", "--disable", "-L", "--fail"] + _CURL_HTTPS_ONLY + ["-K", "-", "-H", "Accept: application/json"],
        input=_curl_config(url),
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            "curl failed while fetching %s: %s" % (shown_address(url), cleaned(message, download_credentials(url)) or "unknown error")
        )
    return json.loads(completed.stdout)


class CredentialSafeRedirect(urllib_request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib_parse.urlparse(newurl)
        if target.scheme != "https":
            raise urllib_error.HTTPError(newurl, code, "Artifact redirect must use HTTPS", headers, fp)
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            # urllib normally copies Authorization to redirected hosts. A
            # public CDN may serve bytes, but never receives the HF credential.
            try:
                same_origin = target.hostname == "huggingface.co" and target.port in (None, 443) and not target.username and not target.password
            except ValueError:
                same_origin = False
            if not same_origin:
                redirected.remove_header("Authorization")
        return redirected


def open_artifact_request(request, context=None, timeout=None):
    opener = urllib_request.build_opener(
        CredentialSafeRedirect(), urllib_request.HTTPSHandler(context=context)
    )
    return opener.open(request, timeout=timeout) if timeout is not None else opener.open(request)


def _request_for_url(url: str):
    headers = artifact_request_headers(url)
    if not headers:
        return url
    return urllib_request.Request(url, headers=headers)


def artifact_request_headers(url: str) -> Dict[str, str]:
    """Return scoped download headers without exposing token values in receipts."""
    return dict(_auth_headers(url))


def download_credentials(address: Optional[str]) -> List[str]:
    """What no message about this download may hold: the secrets of its address, and the Hugging Face token of this machine."""
    return credentials_in(address) + [value.split(" ", 1)[-1] for value in _auth_headers("https://huggingface.co/").values()]


def _curl_config(url: str) -> str:
    """What curl reads from its standard input (`-K -`): the address and the headers. Either can hold a key, and every
    user of this machine can read the arguments of a process."""
    lines = ['header = "%s: %s"\n' % (_curl_config_escape(key), _curl_config_escape(value)) for key, value in _auth_headers(url).items()]
    return "".join(lines) + 'url = "%s"\n' % _curl_config_escape(url)


def _curl_config_escape(value: str) -> str:
    if any(ord(mark) < 32 for mark in str(value)):  # a line break would begin another option of curl
        raise ValueError("The model file's address or its access token has a control character in it.")
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def _auth_headers(url: str) -> Dict[str, str]:
    token = _huggingface_token(url)
    if not token:
        return {}
    return {"Authorization": "Bearer %s" % token}


def _huggingface_token(url: str) -> Optional[str]:
    parsed = urllib_parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co" or parsed.username or parsed.password:
        return None
    try:
        if parsed.port not in (None, 443):
            return None
    except ValueError:
        return None
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        token = (os.environ.get(env_name) or "").strip()
        if token:
            return token
    # Reuse the active personal access token written by `hf auth login`.
    # Environment credentials retain their existing precedence. Never read
    # this file for other origins or send it to InferGrade.
    hf_home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "huggingface"
    )
    token_path = os.path.expanduser(os.environ.get("HF_TOKEN_PATH") or os.path.join(hf_home, "token"))
    try:
        import stat
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        fd = os.open(token_path, flags)
        with os.fdopen(fd, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > 4096:
                return None
            token = handle.read(4097).decode("utf-8").strip()
        if token.startswith("hf_") and 20 <= len(token) <= 256 and all(c.isascii() and (c.isalnum() or c == "_") for c in token):
            return token
    except (OSError, UnicodeError):
        pass
    return None


def _cache_path(
    cache_dir: str,
    artifact: str,
    filename: str,
    expected_sha256: Optional[str],
    revision: Optional[str] = None,
) -> str:
    """Derive a stable cache path for a remote artifact reference."""
    identity = {"artifact": artifact, "filename": filename}
    if revision:
        identity["revision"] = revision
    digest = expected_sha256 or stable_hash(identity, length=16)
    return os.path.join(cache_dir, "%s-%s" % (digest[:16], filename))


def _artifact_cache_revision(artifact: str, revision: Optional[str]) -> Optional[str]:
    """Return the revision component needed for remote cache identity.

    Hugging Face resolves an absent revision as ``main``. Keep absent and
    explicit ``main`` on the historical URI cache key so existing large model
    downloads remain reusable; every other effective revision gets its own
    identity. Revisions do not affect direct HTTP download URLs.
    """
    if not artifact.startswith("hf://"):
        return None
    effective_revision = str(revision or "main")
    return None if effective_revision == "main" else effective_revision


def _existing_cache_path(
    cache_path: str,
    uri_cache_path: Optional[str],
) -> Optional[str]:
    """Find the requested entry or an identical entry cached before pinning."""
    if os.path.isfile(cache_path):
        return cache_path
    if uri_cache_path and os.path.isfile(uri_cache_path):
        return uri_cache_path
    return None


def _install_cache_file_without_overwrite(tmp_path: str, cache_path: str) -> bool:
    """Atomically publish a completed download without replacing a race winner.

    Temp files live in the cache directory, so a hard link is same-filesystem
    and atomic. If another resolver published first, retain and verify that
    winner instead of allowing a later unpinned request to overwrite it.
    """
    try:
        os.link(tmp_path, cache_path)
    except FileExistsError:
        os.unlink(tmp_path)
        return False
    os.unlink(tmp_path)
    return True


def _infer_filename(uri: str) -> str:
    """Infer a filename from a URI when the request omitted one explicitly."""
    parsed = urllib_parse.urlparse(uri)
    path = parsed.path if parsed.scheme in ("http", "https", "file") else uri
    filename = os.path.basename(path)
    if filename:
        return filename
    return "artifact.bin"


def _parse_hf_artifact_reference(uri: str) -> tuple:
    """Split an hf:// URI into repo id and file path."""
    without_scheme = uri[len("hf://") :].strip("/")
    parts = without_scheme.split("/")
    if len(parts) < 3:
        raise ValueError("hf:// artifact references must include repo and file path: %s" % uri)
    return "/".join(parts[:2]), "/".join(parts[2:])


def _is_local_artifact_reference(uri: str) -> bool:
    """Return whether a URI should be treated as an already-local file."""
    if uri.startswith("file://"):
        return True
    return not (uri.startswith("http://") or uri.startswith("https://") or uri.startswith("hf://"))


def _normalize_local_path(uri: str) -> str:
    """Normalize local artifact references into absolute filesystem paths."""
    if uri.startswith("file://"):
        return urllib_request.url2pathname(urllib_parse.urlparse(uri).path)
    return os.path.abspath(uri)


def _is_huggingface_not_found(exc: Exception) -> bool:
    """Return whether an artifact download error looks like an HF 404."""
    message = str(exc).lower()
    return "404" in message or "not found" in message


def _verify_expected_sha256(path: str, actual_sha256: str, expected_sha256: Optional[str]) -> None:
    """Raise when the resolved artifact digest does not match the request contract."""
    if not expected_sha256:
        return
    if actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "SHA256 mismatch for %s. Expected %s, got %s."
            % (path, expected_sha256.lower(), actual_sha256.lower())
        )


def _safe_artifact_filename(candidate: Optional[str]) -> Optional[str]:
    """Return a hub-supplied filename verified to be a plain basename.

    The runner previously joined ``quant_artifact_filename`` (which the hub
    controls via the run config) straight into the cache path. A value like
    ``"../../../etc/passwd"`` would cause ``os.path.abspath`` to resolve
    the cache path outside ``cache_dir``, letting a malicious hub drop
    downloaded bytes anywhere the runner user can write
    (``~/.ssh/authorized_keys``, ``~/.config/infergrade/runner_profile.json``
    to clobber the token, shell rc files, etc.).

    Rather than silently basename-ing and hiding the hub's intent, fail
    loud: reject any filename that contains path separators, null bytes,
    or a ``..`` / ``.`` component. Operators investigating a rejected run
    will see the raw filename the hub asked for.
    """
    if candidate is None:
        return None
    trimmed = str(candidate).strip()
    if not trimmed:
        return None
    if "\x00" in trimmed:
        raise ValueError(
            "Invalid quant_artifact_filename %r: null bytes are not allowed"
            % candidate
        )
    if "/" in trimmed or "\\" in trimmed:
        raise ValueError(
            "Invalid quant_artifact_filename %r: path separators are not allowed"
            % candidate
        )
    if trimmed in {".", ".."}:
        raise ValueError(
            "Invalid quant_artifact_filename %r: traversal components are not allowed"
            % candidate
        )
    # Redundant sanity check - basename should match trimmed now that we have
    # rejected every way a separator could slip through.
    basename = os.path.basename(trimmed)
    if basename != trimmed or not basename:
        raise ValueError(
            "Invalid quant_artifact_filename %r: must be a plain basename"
            % candidate
        )
    return basename


def _require_secure_remote_artifact(uri: str, expected_sha256: Optional[str]) -> None:
    """Gate cleartext remote artifact downloads behind a pinned SHA256.

    ``https://`` and ``hf://`` URIs travel over TLS so TLS itself is the
    integrity guarantee. A plain ``http://`` URI is MITM-able (coffee shop
    wifi, hostile ISP, compromised transparent proxy), and the hub's run
    config is not itself signed, so the only defence left is the pinned
    digest. Refuse to download unpinned ``http://`` artifacts rather than
    silently pulling whatever bytes the network served.
    """
    if not uri:
        return
    if uri.startswith("https://") or uri.startswith("hf://"):
        return
    if uri.startswith("http://"):
        if not expected_sha256:
            raise ValueError(
                "Refusing to download artifact over cleartext http:// without a "
                "pinned quant_artifact_sha256: %s" % shown_address(uri)
            )
        return
    # Any other scheme is rejected upstream by ``artifact_to_download_url``.
