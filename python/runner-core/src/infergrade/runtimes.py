"""Managed runtime metadata and selection helpers."""

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional


RUNTIME_MANIFEST_VERSION = "2026-07-14"
LLAMA_CPP_RUNTIME_ID = "llama-cpp-homebrew-stable-2026-04"
WINDOWS_CUDA_RUNTIME_ID = "llama-cpp-windows-cuda-cli-preview-2026-05"
WINDOWS_CUDA_BINARY_SET = "llama_cpp_windows_cuda_x86_64"
WINDOWS_CUDA_CLAIM_BOUNDARY = (
    "Windows/NVIDIA CUDA is preview-only until a pinned, checksummed runtime and full Hub loop are proven."
)
WINDOWS_CUDA_CANDIDATE_TAG = "b10217"
WINDOWS_CUDA_CANDIDATE_RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/tag/b10217"
WINDOWS_CUDA_CANDIDATE_ASSET_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b10217/llama-b10217-bin-win-cuda-12.4-x64.zip"
)
WINDOWS_CUDA_CANDIDATE_SHA256 = "dd9d505fdf527b0fbad9683581a2af59dda2782a51a346a9d391b9256b4a2af5"
WINDOWS_CUDA_CANDIDATE_SIZE_BYTES = 250449171
WINDOWS_CUDA_CANDIDATE_CUDART_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b10217/cudart-llama-bin-win-cuda-12.4-x64.zip"
)
WINDOWS_CUDA_CANDIDATE_CUDART_SHA256 = "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"
WINDOWS_CUDA_CANDIDATE_CUDART_SIZE_BYTES = 391443627
WINDOWS_CUDA_CANDIDATE_REVIEW_CHECKS = [
    {
        "id": "upstream_release_recorded",
        "status": "recorded",
        "evidence": "ggml-org/llama.cpp release tag and asset URLs are recorded in the runtime manifest.",
    },
    {
        "id": "asset_sha256_digests_pinned",
        "status": "recorded",
        "evidence": "GitHub release-asset SHA-256 digests are recorded for the runtime archive and companion cudart archive.",
    },
    {
        "id": "archive_contents_inspected",
        "status": "passed",
        "evidence": (
            "Both downloaded archives matched GitHub's release-asset digests. The runtime archive contains the "
            "expected llama-cli.exe, llama-server.exe, and llama-perplexity.exe sibling set; the companion contains "
            "only cublas64_12.dll, cublasLt64_12.dll, and cudart64_12.dll."
        ),
    },
    {
        "id": "license_and_runtime_dll_distribution_reviewed",
        "status": "pending",
        "evidence": "License terms and CUDA runtime DLL redistribution boundaries have not been reviewed.",
    },
    {
        "id": "windows_nvidia_version_smoke_completed",
        "status": "pending",
        "evidence": "No Windows/NVIDIA host has completed bounded llama-cli --version smoke for this candidate.",
    },
    {
        "id": "known_good_gguf_run_completed",
        "status": "pending",
        "evidence": "No known-good GGUF run has completed with this candidate.",
    },
    {
        "id": "hub_upload_and_result_reviewed",
        "status": "pending",
        "evidence": "No Hub upload and owner-visible Result review has been completed for this candidate.",
    },
    {
        "id": "secret_free_support_export_captured",
        "status": "pending",
        "evidence": "No secret-free support export has been captured from the proof host.",
    },
]
_CACHE_ENV = "INFERGRADE_RUNTIME_CACHE_DIR"
_MAX_FINGERPRINT_BYTES = 512 * 1024 * 1024


def runtime_cache_root() -> Path:
    return Path(os.environ.get(_CACHE_ENV) or Path.home() / ".cache" / "infergrade" / "runtimes").expanduser()


def llama_cpp_runtime_dir() -> Path:
    return runtime_cache_root() / "llama.cpp"


def selected_llama_cpp_runtime_path() -> Path:
    return llama_cpp_runtime_dir() / "selected_runtime.json"


def runtime_binary_fingerprint(path: Optional[str], max_bytes: int = _MAX_FINGERPRINT_BYTES) -> Dict[str, Any]:
    """Return bounded, secret-free provenance for a selected runtime binary."""
    payload: Dict[str, Any] = {
        "path_present": bool(path),
        "status": "missing_path" if not path else "unknown",
        "size_bytes": None,
        "sha256": None,
    }
    if not path:
        return payload
    try:
        stat_result = os.stat(path)
    except OSError as exc:
        payload["status"] = "unavailable"
        payload["error"] = exc.__class__.__name__
        return payload
    size_bytes = int(stat_result.st_size)
    payload["size_bytes"] = size_bytes
    payload["mtime_ns"] = int(getattr(stat_result, "st_mtime_ns", 0) or 0)
    if not os.path.isfile(path):
        payload["status"] = "not_file"
        return payload
    if size_bytes > max_bytes:
        payload["status"] = "too_large"
        payload["max_bytes"] = max_bytes
        return payload
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        payload["status"] = "unavailable"
        payload["error"] = exc.__class__.__name__
        return payload
    payload["status"] = "recorded"
    payload["sha256"] = digest.hexdigest()
    return payload


def windows_cuda_candidate_manifest() -> Dict[str, Any]:
    """Return the pinned-but-unvalidated Windows CUDA runtime candidate."""
    return {
        "status": "candidate_pinned_not_validated",
        "selected_for_review_at": "2026-08-02",
        "upstream": {
            "project": "ggml-org/llama.cpp",
            "tag": WINDOWS_CUDA_CANDIDATE_TAG,
            "release_url": WINDOWS_CUDA_CANDIDATE_RELEASE_URL,
            "digest_source": "github_release_asset_digest",
        },
        "platform": {
            "system": "windows",
            "arch": "x86_64",
            "accelerator": "cuda",
            "cuda_major": "12",
            "cuda_runtime": "12.4",
        },
        "artifacts": [
            {
                "role": "llama_cpp_binaries",
                "url": WINDOWS_CUDA_CANDIDATE_ASSET_URL,
                "sha256": WINDOWS_CUDA_CANDIDATE_SHA256,
                "size_bytes": WINDOWS_CUDA_CANDIDATE_SIZE_BYTES,
                "format": "zip",
                "required": True,
            },
            {
                "role": "cuda_runtime_dlls",
                "url": WINDOWS_CUDA_CANDIDATE_CUDART_URL,
                "sha256": WINDOWS_CUDA_CANDIDATE_CUDART_SHA256,
                "size_bytes": WINDOWS_CUDA_CANDIDATE_CUDART_SIZE_BYTES,
                "format": "zip",
                "required": "host_dependent",
            },
        ],
        "expected_binaries": ["llama-cli.exe", "llama-server.exe", "llama-perplexity.exe"],
        "validation_required": [
            "inspect_archive_contents",
            "verify_sha256_before_extracting",
            "run_version_smoke_on_windows_nvidia_host",
            "run_known_good_gguf",
            "upload_result_to_hub",
            "capture_secret_free_support_export",
            "review_license_and_runtime_dll_distribution",
        ],
        "review": {
            "status": "blocked",
            "status_reason": "static_archive_review_complete_hardware_and_license_pending",
            "checks": [dict(item) for item in WINDOWS_CUDA_CANDIDATE_REVIEW_CHECKS],
        },
        "managed_download_enabled": False,
        "claim_boundary": WINDOWS_CUDA_CLAIM_BOUNDARY,
    }


def known_llama_cpp_runtimes() -> List[Dict[str, Any]]:
    return [
        {
            "runtime_id": LLAMA_CPP_RUNTIME_ID,
            "backend": "llama.cpp",
            "version_label": "homebrew stable",
            "source": "homebrew",
            "provenance": "Homebrew formula `llama.cpp`; inspect with `brew info llama.cpp` before executing.",
            "platforms": [{"system": "Darwin", "machine": "arm64"}],
            "install_command": ["brew", "install", "llama.cpp"],
            "binary_names": {
                "cli": "llama-cli",
                "server": "llama-server",
                "perplexity": "llama-perplexity",
            },
            "checksum": None,
            "notes": [
                "Recommended managed path for Apple Silicon native benchmarking.",
                "No command is run unless the operator passes --execute.",
            ],
        },
        {
            "runtime_id": WINDOWS_CUDA_RUNTIME_ID,
            "backend": "llama.cpp",
            "version_label": "Windows CUDA CLI preview",
            "source": "user_selected",
            "provenance": "Windows/NVIDIA CUDA remains CLI-only until a pinned, checksummed upstream llama.cpp CUDA artifact is selected and validated.",
            "platforms": [{"system": "Windows", "machine": "AMD64"}, {"system": "Windows", "machine": "x86_64"}],
            "install_command": [],
            "binary_names": {
                "cli": "llama-cli.exe",
                "server": "llama-server.exe",
                "perplexity": "llama-perplexity.exe",
            },
            "binary_set": WINDOWS_CUDA_BINARY_SET,
            "checksum": None,
            "candidate_manifest": windows_cuda_candidate_manifest(),
            "support_tier": "preview",
            "notes": [
                "Technical-beta prep only; not a supported public path.",
                "A Windows CUDA upstream artifact is pinned as a review candidate, but managed download remains disabled until hardware validation and license review complete.",
                "Users must explicitly select an existing CUDA-capable llama.cpp binary for preflight.",
                "CUDA requests must not silently fall back to CPU evidence.",
            ],
        },
    ]


def _native_reported_error(receipt: Dict[str, Any], *, nested: bool = True) -> bool:
    """Reject explicit errors anywhere in data returned to the CLI, even at exit zero."""
    pending = [receipt]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if "error" in value or value.get("status") in ("error", "failed"):
                return True
            if nested:
                pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return False


def _valid_native_runtime(record: Any) -> bool:
    if not isinstance(record, dict):
        return False
    runtime_id = record.get("runtime_id")
    archive = record.get("archive")
    return (isinstance(runtime_id, str) and bool(runtime_id.strip())
            and all(record.get(field) is None or isinstance(record[field], str)
                    for field in ("version_label", "support_tier", "source"))
            and isinstance(record.get("supported_on_this_platform", False), bool)
            and ("archive" not in record or (isinstance(archive, dict)
                 and isinstance(archive.get("url"), str) and bool(archive["url"].strip()))))


def _validated_list(receipt: Dict[str, Any]) -> Dict[str, Any]:
    """``runtime list`` success shape: a ``runtimes`` list of runtime records (mappings)."""
    runtimes = receipt.get("runtimes")
    if _native_reported_error(receipt) or not isinstance(runtimes, list) \
            or not all(_valid_native_runtime(item) for item in runtimes):
        raise NativeRuntimeCommandError("invalid_receipt", "list", "Native Runner returned an invalid runtime list.")
    return receipt


def runtime_manifest() -> Dict[str, Any]:
    if shutil.which("infergrade-runner"):
        return _validated_list(_native_runtime_command(["list"]))
    return {
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "runtime_family": "llama.cpp",
        "runtimes": known_llama_cpp_runtimes(),
    }


def find_known_runtime(runtime_id: Optional[str] = None) -> Dict[str, Any]:
    wanted = runtime_id or LLAMA_CPP_RUNTIME_ID
    for item in known_llama_cpp_runtimes():
        if item["runtime_id"] == wanted:
            return item
    raise ValueError("Unknown managed llama.cpp runtime id: %s" % wanted)


def platform_supported(runtime: Dict[str, Any]) -> bool:
    system = platform.system()
    machine = platform.machine()
    return any(item.get("system") == system and item.get("machine") in (machine, "*") for item in runtime.get("platforms") or [])


def selected_llama_cpp_runtime() -> Optional[Dict[str, Any]]:
    path = selected_llama_cpp_runtime_path()
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def managed_llama_cpp_binary_path(kind: str) -> Optional[str]:
    selection = selected_llama_cpp_runtime() or {}
    binaries = selection.get("binaries") or {}
    path = binaries.get(kind)
    return path if path and shutil.which(path) else None


def _is_windows_cuda_runtime(runtime: Dict[str, Any]) -> bool:
    return runtime.get("runtime_id") == WINDOWS_CUDA_RUNTIME_ID or runtime.get("binary_set") == WINDOWS_CUDA_BINARY_SET


def _sibling_binary_path(cli_path: Optional[str], binary_name: Optional[str]) -> Optional[str]:
    if not cli_path or not binary_name:
        return None
    return str(Path(cli_path).parent / binary_name)


def _which_first(candidates: List[Optional[str]]) -> Optional[str]:
    for candidate in candidates:
        if not candidate:
            continue
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _local_runtime_id(cli_fingerprint: Dict[str, Any]) -> str:
    digest = cli_fingerprint.get("sha256")
    if cli_fingerprint.get("status") != "recorded" or not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError(
            "Cannot select existing llama.cpp runtime; the selected llama-cli binary could not be fingerprinted."
        )
    return "llama-cpp-local-%s" % digest


def select_llama_cpp_runtime(
    runtime_id: Optional[str] = None,
    cli_path: Optional[str] = None,
    server_path: Optional[str] = None,
    perplexity_path: Optional[str] = None,
) -> Dict[str, Any]:
    local_binary_selection = runtime_id is None and bool(cli_path)
    if local_binary_selection:
        executable_suffix = ".exe" if platform.system() == "Windows" else ""
        runtime = {
            "binary_names": {
                "cli": "llama-cli%s" % executable_suffix,
                "server": "llama-server%s" % executable_suffix,
                "perplexity": "llama-perplexity%s" % executable_suffix,
            }
        }
    else:
        runtime = find_known_runtime(runtime_id)
    names = runtime.get("binary_names") or {}
    if cli_path and Path(cli_path).name.lower() == "llama.exe":
        sibling = Path(cli_path).with_name("llama-cli.exe")
        if not sibling.is_file():
            raise RuntimeError("llama.exe is the standalone launcher. Use Desktop managed setup or select llama-cli.exe from the full official archive.")
        cli_path = str(sibling)
    selected_cli = shutil.which(cli_path or names.get("cli") or "llama-cli")
    infer_siblings = bool(cli_path and selected_cli)
    sibling_server = _sibling_binary_path(selected_cli, names.get("server")) if infer_siblings else None
    sibling_perplexity = _sibling_binary_path(selected_cli, names.get("perplexity")) if infer_siblings else None
    if _is_windows_cuda_runtime(runtime):
        server_candidates = [server_path] if server_path else [sibling_server]
        perplexity_candidates = [perplexity_path] if perplexity_path else [sibling_perplexity]
    else:
        server_candidates = [server_path] if server_path else [sibling_server, names.get("server"), "llama-server"]
        perplexity_candidates = (
            [perplexity_path] if perplexity_path else [sibling_perplexity, names.get("perplexity"), "llama-perplexity"]
        )
    resolved = {
        "cli": selected_cli,
        "server": _which_first(server_candidates),
        "perplexity": _which_first(perplexity_candidates),
    }
    required_kinds = ("cli", "server", "perplexity") if _is_windows_cuda_runtime(runtime) else ("cli", "server")
    missing = [name for name in required_kinds if not resolved.get(name)]
    if missing:
        if local_binary_selection:
            raise RuntimeError(
                "Cannot select existing local llama.cpp runtime; missing required binary kind(s): %s"
                % ", ".join(missing)
            )
        raise RuntimeError(
            "Cannot select managed llama.cpp runtime %s; missing required binary kind(s): %s"
            % (runtime["runtime_id"], ", ".join(missing))
        )
    binary_fingerprints = {
        kind: runtime_binary_fingerprint(path)
        for kind, path in resolved.items()
        if path
    }
    payload = {
        "runtime_id": _local_runtime_id(binary_fingerprints["cli"]) if local_binary_selection else runtime["runtime_id"],
        "backend": "llama.cpp",
        "version_label": "existing local binary" if local_binary_selection else runtime.get("version_label"),
        "source": "selected_existing" if local_binary_selection else runtime.get("source"),
        "channel": "local_binary" if local_binary_selection else runtime.get("channel"),
        "provenance": (
            "User-selected existing llama.cpp binary. InferGrade recorded its local fingerprint but did not install or authenticate its distribution source."
            if local_binary_selection
            else runtime.get("provenance")
        ),
        "runtime_identity_basis": (
            "cli_sha256" if local_binary_selection else "explicit_runtime_id" if runtime_id else "registered_runtime_id"
        ),
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "binaries": resolved,
        "binary_fingerprints": binary_fingerprints,
        "selected_at_platform": {"system": platform.system(), "machine": platform.machine()},
    }
    if not local_binary_selection:
        for key in ("binary_set", "support_tier", "checksum", "notes"):
            if key in runtime:
                payload[key] = runtime.get(key)
    if _is_windows_cuda_runtime(runtime):
        payload["checksum_verified"] = bool(runtime.get("checksum"))
        payload["checksum_status"] = (
            "pinned_checksum_verified"
            if runtime.get("checksum")
            else "user_selected_unverified"
        )
        payload["claim_boundary"] = WINDOWS_CUDA_CLAIM_BOUNDARY
        payload["selection_warning"] = WINDOWS_CUDA_CLAIM_BOUNDARY
    llama_cpp_runtime_dir().mkdir(parents=True, exist_ok=True)
    with open(selected_llama_cpp_runtime_path(), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return payload


class NativeRuntimeCommandError(RuntimeError):
    """A native ``infergrade-runner runtime`` command was unavailable, failed, or returned an unusable result.

    ``kind`` is ``missing_cli``, ``command_error``, ``operation_failed``, ``invalid_receipt`` or ``unconfirmed`` (a readable result
    that does not confirm the requested managed selection); ``operation`` is the runtime
    subcommand and ``returncode`` the native exit status for ``operation_failed``. The message keeps its
    previous wording for existing callers. It can contain native stderr, so CLI output should be built from
    ``kind``, ``operation`` and ``returncode`` instead.
    """

    def __init__(self, kind: str, operation: str, message: str, returncode: Optional[int] = None):
        super().__init__(message)
        self.kind, self.operation, self.returncode = kind, operation, returncode


def _native_runtime_command(arguments: List[str]) -> Dict[str, Any]:
    operation = arguments[0] if arguments else ""
    executable = shutil.which("infergrade-runner")
    if not executable:
        raise NativeRuntimeCommandError(
            "missing_cli", operation,
            "Install the native InferGrade Runner CLI or use Desktop → Make runtime ready. "
            "The compatibility Python CLI needs infergrade-runner on PATH for managed installation. "
            "Docker and WSL are optional."
        )
    try:
        completed = subprocess.run([executable, "runtime", *arguments], capture_output=True, text=True)
    except (OSError, UnicodeError) as exc:
        # Decoding can fail after the native process already changed the selected runtime.
        raise NativeRuntimeCommandError(
            "command_error", operation, "Could not run the native Runner command or read its output."
        ) from exc
    if completed.returncode:
        raise NativeRuntimeCommandError("operation_failed", operation,
                                        (completed.stderr or "Managed native runtime operation failed.").strip(),
                                        returncode=completed.returncode)
    try:
        receipt = json.loads(completed.stdout)
    except ValueError as exc:
        raise NativeRuntimeCommandError("invalid_receipt", operation,
                                        "Native Runner returned an invalid runtime receipt.") from exc
    if not isinstance(receipt, dict):  # callers read it with .get(); a list or scalar is not a receipt
        raise NativeRuntimeCommandError("invalid_receipt", operation, "Native Runner returned an invalid runtime receipt.")
    return receipt


_RUNTIME_BUILD_ID = re.compile(r"[0-9a-f]{64}")


def _confirmed_install(result: Dict[str, Any], requested_runtime_id: Optional[str]) -> Dict[str, Any]:
    """Return the selection of a confirmed managed install, or raise ``unconfirmed``.

    The native Runner reports success as ``{"status": "selected", "selection": {"runtime_id": ...,
    "runtime_build": {"runtime_build_id": <sha256>, ...}, ...}}`` (runner-engine lib.rs, managed install).
    An explicitly requested runtime ID must be the one selected.
    """
    selection = result.get("selection")
    build = selection.get("runtime_build") if isinstance(selection, dict) else None
    runtime_id = selection.get("runtime_id") if isinstance(selection, dict) else None
    if _native_reported_error(result) or result.get("status") != "selected" or not isinstance(build, dict) \
            or type(runtime_id) is not str or not runtime_id.strip() \
            or type(build.get("runtime_build_id")) is not str \
            or not _RUNTIME_BUILD_ID.fullmatch(build["runtime_build_id"]) \
            or (requested_runtime_id is not None and runtime_id != requested_runtime_id):
        raise NativeRuntimeCommandError("unconfirmed", "install",
                                        "Native Runner did not confirm the requested managed runtime selection.")
    return selection


def prepare_native_listener_runtime(emit_progress=None, prefer_managed=False) -> None:
    """Make first-start setup part of starting the paired native listener.

    Preserve an existing or explicit selection. Never repair a broken custom
    runtime by silently switching its build or accelerator.
    Installation prefers the managed default over unselected system binaries;
    ordinary listener starts retain the existing system-runtime path.
    """
    selection = selected_llama_cpp_runtime()
    install_default = prefer_managed and not selection and not any(
        os.environ.get("INFERGRADE_LLAMA_CPP_" + kind) for kind in ("CLI", "SERVER")
    )
    paths = {}
    for kind, name in (("cli", "llama-cli"), ("server", "llama-server")):
        explicit = os.environ.get("INFERGRADE_LLAMA_CPP_" + kind.upper())
        if explicit:
            paths[kind] = shutil.which(explicit)
        elif install_default:
            paths[kind] = None
        else:
            paths[kind] = managed_llama_cpp_binary_path(kind)
            if not paths[kind] and not selection:
                paths[kind] = shutil.which(name)
        if explicit and not paths[kind]:
            raise RuntimeError("The configured %s runtime binary is unavailable: %s" % (name, explicit))
    if not all(paths.values()):
        if selection or any(paths.values()):
            raise RuntimeError("The selected llama.cpp runtime is incomplete. Its llama-cli and llama-server must both be available.")
        if emit_progress:
            emit_progress("Preparing llama.cpp for this machine. First-start setup may download the runtime.")
        install_llama_cpp_runtime(execute=True)
        selection = selected_llama_cpp_runtime()
        paths = {kind: managed_llama_cpp_binary_path(kind) for kind in paths}
        if not all(paths.values()):
            raise RuntimeError("Runtime installation did not provide both llama-cli and llama-server.")
    for kind, path in paths.items():
        try:
            result = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("llama.cpp %s could not start: %s" % (kind, exc)) from exc
        if result.returncode:
            detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[:4096]
            raise RuntimeError("llama.cpp %s could not start (exit %s): %s" % (kind, result.returncode, detail or "no diagnostic output"))
    if (selection or {}).get("accelerator") == "cuda" and not os.environ.get("INFERGRADE_LLAMA_CPP_CLI"):
        try:
            result = subprocess.run([paths["cli"], "--verbose", "--list-devices"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("The managed CUDA runtime could not inspect NVIDIA devices: %s" % exc) from exc
        if result.returncode or not re.search(r"^\s*CUDA\d+:", result.stdout or "", re.MULTILINE):
            detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[:4096]
            backend = Path(paths["cli"]).parent / "libggml-cuda.so"
            if backend.is_file() and platform.system() == "Linux" and shutil.which("ldd"):
                try:
                    loader = subprocess.run(["ldd", str(backend)], capture_output=True, text=True, timeout=15)
                    missing = re.findall(r"^\s*(\S+)\s+=>\s+not found", loader.stdout or "", re.MULTILINE)
                    redistributables = [name for name in missing if name != "libcuda.so.1"]
                    if redistributables:
                        raise RuntimeError("The managed CUDA backend could not load. Missing libraries: %s. %s" % (", ".join(redistributables), detail))
                    if "libcuda.so.1" in missing:
                        detail = "Host NVIDIA driver library libcuda.so.1 is unavailable. " + detail
                except (OSError, subprocess.TimeoutExpired):
                    pass
            raise RuntimeError("The managed CUDA runtime could not detect a usable NVIDIA device. Check CUDA visibility, runtime dependencies, and the NVIDIA driver. %s" % detail)
    if (selection or {}).get("accelerator") == "vulkan" and not os.environ.get("INFERGRADE_LLAMA_CPP_CLI"):
        try:
            result = subprocess.run([paths["cli"], "--list-devices"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError("The managed Vulkan runtime could not inspect GPU devices: %s" % exc) from exc
        if result.returncode or not re.search(r"^\s*Vulkan\d+:", result.stdout or "", re.MULTILINE):
            detail = ((result.stderr or "") + "\n" + (result.stdout or "")).strip()[:4096]
            raise RuntimeError(
                "The managed Vulkan runtime found no usable AMD/Intel GPU. Install the GPU's Vulkan driver "
                "(e.g. mesa-vulkan-drivers) or set INFERGRADE_ACCELERATOR=cpu to benchmark on the CPU. %s" % detail
            )
    if emit_progress:
        emit_progress("Native runtime ready.")


def install_llama_cpp_runtime(runtime_id: Optional[str] = None, execute: bool = False,
                              confirm_selection: bool = False) -> Dict[str, Any]:
    """Plan or install a runtime.

    ``confirm_selection`` (used by the ``install-runtime`` CLI) requires the native install result to confirm
    the selected runtime, see ``_confirmed_install``. The listener's first-start path checks the selected
    binaries itself afterwards and keeps the previous behaviour."""
    # The Rust engine owns downloads, archive safety and immutable build receipts.
    # Explicit legacy Homebrew/manual IDs retain their original compatibility path.
    if runtime_id is None or runtime_id not in (LLAMA_CPP_RUNTIME_ID, WINDOWS_CUDA_RUNTIME_ID):
        if execute:
            args = ["install"] + (["--runtime-id", runtime_id] if runtime_id else [])
            result = _native_runtime_command(args)
            selection = _confirmed_install(result, runtime_id) if confirm_selection else result.get("selection")
            return {"action": "installed", "selected": selection, "receipt": result}
        if not shutil.which("infergrade-runner"):
            return {"action": "plan", "selected": None, "supported_on_this_platform": False,
                    "runtime": {"runtime_id": runtime_id, "backend": "llama.cpp",
                                "version_label": "native managed runtime", "source": "native_runner",
                                "install_command": ["infergrade-runner", "runtime", "install"]},
                    "message": "Use Desktop → Make runtime ready, or install the native infergrade-runner CLI on PATH. Docker and WSL are optional."}
        result = _native_runtime_command(["plan"])
        recommended = result.get("recommended_runtime")
        # The plan also includes optional binary diagnostics. Only the recommendation is returned.
        if (_native_reported_error(result, nested=False) or "recommended_runtime" not in result
                or (recommended is not None and
                    (not _valid_native_runtime(recommended) or _native_reported_error(recommended)))):
            raise NativeRuntimeCommandError("invalid_receipt", "plan", "Native Runner returned an invalid runtime plan.")
        if recommended is None:  # a valid plan with no managed recommendation for this machine
            return {"action": "plan", "runtime": {}, "selected": None, "supported_on_this_platform": False,
                    "message": "No managed runtime is recommended for this machine. Nothing was downloaded."}
        runtime = recommended
        supported = runtime.get("supported_on_this_platform", bool(runtime.get("archive")))
        return {"action": "plan", "runtime": runtime, "selected": None,
                "supported_on_this_platform": supported,
                "message": ("No runtime was downloaded. Re-run with --execute to install the pinned native runtime."
                            if supported is True else
                            "No runtime was downloaded. The recommended runtime is not installable on this machine.")}
    runtime = find_known_runtime(runtime_id)
    payload = {
        "runtime": runtime,
        "cache_dir": str(llama_cpp_runtime_dir()),
        "supported_on_this_platform": platform_supported(runtime),
        "execute": execute,
        "selected": None,
        "action": "plan",
    }
    if not execute:
        payload["message"] = "No install command was run. Re-run with --execute after inspecting the plan."
        return payload
    if not payload["supported_on_this_platform"]:
        raise RuntimeError("Managed runtime %s is not supported on this platform." % runtime["runtime_id"])
    command = list(runtime.get("install_command") or [])
    if not command:
        raise RuntimeError("Managed runtime %s does not define an install command." % runtime["runtime_id"])
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "Managed runtime install failed.").strip())
    payload["action"] = "installed"
    payload["install_stdout"] = completed.stdout
    payload["install_stderr"] = completed.stderr
    payload["selected"] = select_llama_cpp_runtime(runtime["runtime_id"])
    return payload
