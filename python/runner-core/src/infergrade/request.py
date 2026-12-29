"""Load and normalize InferGrade run requests from multiple entrypoints."""

import argparse
import copy
import json
import os
import socket
import re
from typing import Any, Callable, Dict, List, Optional
from urllib import error as urllib_error
from urllib import request as urllib_request

from infergrade.benchmark_catalog import normalize_request_selection
from infergrade.models import RunRequest
from infergrade.native_cuda_devices import requested_uuids
from infergrade.tls import verified_https_context


# Conservative regex for a docker-style image reference. Accepts the common
# forms we use (``ubuntu:latest``, ``registry/project/image:tag``,
# ``image@sha256:...``) while rejecting references that would be parsed as
# flags by ``docker run`` (leading ``-``) or that contain whitespace or
# other characters that have no business inside an image name.
_IMAGE_REFERENCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,255}$")

# Runtime fields that must never be supplied by a remote hub. These steer the
# runner at specific local binaries, so letting a hub populate them would
# allow a compromised or malicious hub to run arbitrary executables on the
# runner via ``shutil.which`` + ``subprocess.run``. Operators can still set
# them via CLI flags, env vars, or a locally-authored request file.
_HUB_FORBIDDEN_RUNTIME_FIELDS = (
    "llama_cpp_cli_path",
    "llama_cpp_cli",
    "llama_cpp_server_path",
    "llama_cpp_server",
    "llama_cpp_perplexity_path",
    "llama_cpp_perplexity",
)


def sanitize_hub_supplied_payload(data: Any) -> Any:
    """Reject hub-originated run config fields that could hijack subprocess argv.

    Applied to payloads sourced from the hub (``request_from_url``,
    ``request_from_run_config_document``). Mutates a deep copy so callers can
    still hold the original response for logging. Raises ``ValueError`` when a
    forbidden field is present or when ``backend_image`` is not a plain image
    reference — failing loud surfaces hub-side bugs instead of silently
    dropping a field an operator might actually need.
    """
    if not isinstance(data, dict):
        return data
    sanitized = copy.deepcopy(data)
    nested = sanitized.get("request") if isinstance(sanitized.get("request"), dict) else sanitized
    runtime = nested.get("runtime")
    if isinstance(runtime, dict):
        for key in _HUB_FORBIDDEN_RUNTIME_FIELDS:
            value = runtime.get(key)
            if value:
                raise ValueError(
                    "Hub-supplied run config must not set runtime.%s; native binary "
                    "paths are operator-owned." % key
                )
        image = runtime.get("backend_image")
        if image is not None and image != "":
            if not isinstance(image, str) or not _IMAGE_REFERENCE_RE.match(image):
                raise ValueError(
                    "Hub-supplied backend_image %r is not a valid image reference." % image
                )
        selector = runtime.get("runtime_selector")
        if isinstance(selector, dict):
            binary = selector.get("binary")
            if isinstance(binary, dict) and binary.get("path"):
                raise ValueError(
                    "Hub-supplied run config must not set runtime.runtime_selector.binary.path; "
                    "native binary paths are operator-owned."
                )
    return sanitized


def _optional_import_yaml():
    """Import PyYAML lazily so JSON-only setups keep working without extras."""
    try:
        import yaml  # type: ignore
    except ImportError:
        yaml = None
    return yaml


def request_from_cli(args: argparse.Namespace) -> RunRequest:
    """Build a run request from parsed CLI arguments."""
    request = RunRequest(
        model=args.model,
        backend=args.backend,
        tier=args.tier,
        tier_was_explicit=args.tier is not None,
        capability_suite_ids=[],
        benchmark_group_ids=[],
        benchmark_check_ids=[],
        benchmark_shortcut_id=None,
        quant_artifact=args.quant_artifact,
        quant_artifact_sha256=args.quant_artifact_sha256,
        quant_artifact_filename=args.quant_artifact_filename,
        quant_artifact_revision=args.quant_artifact_revision,
        quant_artifact_cache_dir=args.artifact_cache_dir,
        backend_image=args.backend_image,
        llama_cpp_cli_path=getattr(args, "llama_cpp_cli_path", None),
        llama_cpp_server_path=getattr(args, "llama_cpp_server_path", None),
        llama_cpp_perplexity_path=getattr(args, "llama_cpp_perplexity_path", None),
        runtime_selector={},
        ontology_hints={},
        use_case=args.use_case,
        deployment_profiles=list(args.deployment_profiles or []),
        execution_mode=args.execution_mode or ("local_native" if args.backend == "llama.cpp" else "local_container"),
        output_dir=args.output,
        resume=bool(getattr(args, "resume", False)),
        upload=args.upload,
        backend_flags=list(args.backend_flags or []),
        cuda_device_uuids=list(getattr(args, "cuda_device_uuids", None) or []),
        generation_preset=args.generation_preset,
        cloud_provider=args.cloud_provider,
        cloud_instance_type=args.cloud_instance_type,
        cost_source=args.cost_source,
        hourly_rate_usd=args.hourly_rate_usd,
        capability=args.capability,
        submitter=args.submitter,
        evidence_source=getattr(args, "evidence_source", None),
        notes=args.notes,
        run_config_id=getattr(args, "run_config_id", None),
        run_config_name=getattr(args, "run_config_name", None),
        run_config_source=getattr(args, "run_config_source", None),
        simulate=not args.real_run,
    )
    return normalize_request_selection(request)


# The request fields ``request_from_dict`` reads, by section. A test records what the loader really asks for and
# compares it with this table, so the two cannot drift apart.
REQUEST_FIELDS_READ = {
    "run": {
        "model", "backend", "tier", "capability_suite_ids", "benchmark_group_ids", "benchmark_check_ids",
        "benchmark_shortcut_id", "quant_artifact", "use_case", "deployment_profiles", "deployment_warmup_runs",
        "deployment_measured_runs", "execution_mode", "output_dir", "resume", "upload", "cloud_provider",
        "cloud_instance_type", "capability",
    },
    "overrides": {"backend_flags", "cuda_device_uuids", "generation_preset"},
    "cost": {"source", "hourly_rate_usd"},
    "runtime": {
        "artifact_cache_dir", "backend_image", "llama_cpp_cli_path", "llama_cpp_cli", "llama_cpp_server_path",
        "llama_cpp_server", "llama_cpp_perplexity_path", "llama_cpp_perplexity", "runtime_selector",
    },
    "artifacts": {"quantized_weights"},
    "artifacts.quantized_weights": {"uri", "sha256", "filename", "revision", "download_size_bytes", "source"},
    "metadata": {"submitter", "evidence_source", "notes"},
}
# Descriptive fields that configure nothing, so ignoring them cannot surprise anyone.
_DESCRIPTIVE_FIELDS = {"metadata.tags", "cost.notes", "cost.job_cost_usd"}
_NOT_SETTINGS = {"spec_version", "ontology_hints"}
# What a run config holds beside the request it wraps.
_RUN_CONFIG_FIELDS = {"run_config_spec_version", "run_config_id", "name", "description", "created_at", "created_by",
                      "tags", "request"}


def _printable(name: Any) -> str:
    """A field name from someone's file, safe to print: no control or formatting characters, bounded length."""
    text = "".join(ch if ch.isprintable() else "?" for ch in str(name))
    return text if len(text) <= 60 else text[:57] + "..."


def ignored_request_fields(data: Dict[str, Any]) -> List[str]:
    """Say, one line per field, which settings in a request document this Runner will not act on.

    The loader reads fields by name and has never rejected others, so a misplaced or unsupported setting used to
    vanish without a word while the run went ahead on defaults. Field values are never repeated.
    """
    if not isinstance(data, dict):
        return []
    lines: List[str] = []

    def report(path: str, name: Any) -> None:
        if name == "resume":
            lines.append("%s has no effect in a request file; pass --resume" % path)
            return
        homes = sorted(home for home, names in REQUEST_FIELDS_READ.items() if name in names)
        where = "; it is read from %s" % " or ".join("%s.%s" % (home, name) for home in homes) if homes else \
            " in this Runner"
        lines.append("%s has no effect%s" % (path, where))

    def check(section: str, value: Any) -> None:
        if not isinstance(value, dict):
            return
        for name in value:
            path = "%s.%s" % (section, name)
            if path in REQUEST_FIELDS_READ:
                check(path, value[name])
            if path == "run.resume":
                report(path, name)
            elif name not in REQUEST_FIELDS_READ[section] and path not in _DESCRIPTIVE_FIELDS:
                report("%s.%s" % (section, _printable(name)), name)

    if "request" in data and "run_config_id" in data:
        # A run config wraps the request. Settings left beside it are not merged into it.
        for name in data:
            if name in REQUEST_FIELDS_READ or name in _NOT_SETTINGS:
                lines.append("%s beside request has no effect; put it inside request" % _printable(name))
            elif name not in _RUN_CONFIG_FIELDS:
                report(_printable(name), name)
        data = data["request"]
        if not isinstance(data, dict):
            return sorted(lines)
    for section, value in data.items():
        if section in REQUEST_FIELDS_READ and section != "artifacts.quantized_weights":
            check(section, value)
        elif section not in _NOT_SETTINGS:
            report(_printable(section), section)
    return sorted(lines)


def request_from_file(path: str, simulate: bool = True, warn: Optional[Callable[[str], None]] = None) -> RunRequest:
    """Load a request document from disk and normalize it into a RunRequest."""
    suffix = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as handle:
        raw = handle.read()
    if suffix in (".json",):
        data = json.loads(raw)
    else:
        yaml = _optional_import_yaml()
        if yaml is None:
            raise ValueError("PyYAML is required to load YAML request files.")
        data = yaml.safe_load(raw)
    if warn is not None:
        for line in ignored_request_fields(data):
            warn(line)
    return request_from_dict(data, simulate=simulate, run_config_source=path)


def request_from_url(url: str, simulate: bool = True) -> RunRequest:
    """Load a JSON request document from a remote URL."""
    try:
        with urllib_request.urlopen(url, context=verified_https_context(url), timeout=30) as response:
            payload = response.read().decode("utf-8")
    except socket.timeout as exc:  # urllib leaves this bare when the wait is for the answer
        raise urllib_error.URLError(exc) from None
    data = json.loads(payload)
    data = sanitize_hub_supplied_payload(data)
    return request_from_dict(data, simulate=simulate, run_config_source=url)


def request_from_dict(data: Dict[str, Any], simulate: bool = True, run_config_source: str = None) -> RunRequest:
    """Normalize raw request or run-config payloads into a RunRequest."""
    run_config = None
    if "request" in data and "run_config_id" in data:
        run_config = data
        data = data["request"]
    run = data.get("run", {})
    overrides = data.get("overrides", {})
    cost = data.get("cost", {})
    runtime = data.get("runtime", {})
    artifacts = data.get("artifacts", {})
    quantized_weights = artifacts.get("quantized_weights", {})
    metadata = data.get("metadata", {})
    ontology_hints = data.get("ontology_hints", {})
    quant_artifact = run.get("quant_artifact") or quantized_weights.get("uri")
    request = RunRequest(
        model=run["model"],
        backend=run["backend"],
        tier=run.get("tier", "canary"),
        tier_was_explicit="tier" in run,
        capability_suite_ids=list(run.get("capability_suite_ids", [])),
        benchmark_group_ids=list(run.get("benchmark_group_ids", [])),
        benchmark_check_ids=list(run.get("benchmark_check_ids", [])),
        benchmark_shortcut_id=run.get("benchmark_shortcut_id"),
        quant_artifact=quant_artifact,
        quant_artifact_sha256=quantized_weights.get("sha256"),
        quant_artifact_filename=quantized_weights.get("filename"),
        quant_artifact_revision=quantized_weights.get("revision"),
        quant_artifact_download_size_bytes=quantized_weights.get("download_size_bytes"),
        quant_artifact_source=dict(quantized_weights.get("source") or {}),
        quant_artifact_cache_dir=runtime.get("artifact_cache_dir"),
        backend_image=runtime.get("backend_image"),
        llama_cpp_cli_path=runtime.get("llama_cpp_cli_path") or runtime.get("llama_cpp_cli"),
        llama_cpp_server_path=runtime.get("llama_cpp_server_path") or runtime.get("llama_cpp_server"),
        llama_cpp_perplexity_path=runtime.get("llama_cpp_perplexity_path") or runtime.get("llama_cpp_perplexity"),
        runtime_selector=dict(runtime.get("runtime_selector") or {}),
        ontology_hints=dict(ontology_hints or {}),
        use_case=run.get("use_case"),
        deployment_profiles=list(run.get("deployment_profiles", [])),
        deployment_warmup_runs=run.get("deployment_warmup_runs"),
        deployment_measured_runs=run.get("deployment_measured_runs"),
        execution_mode=run.get("execution_mode") or ("local_native" if run["backend"] == "llama.cpp" else "local_container"),
        output_dir=run.get("output_dir"),
        resume=bool(run.get("resume", False)),
        upload=bool(run.get("upload", False)),
        backend_flags=list(overrides.get("backend_flags", [])),
        cuda_device_uuids=copy.deepcopy(overrides.get("cuda_device_uuids", [])),
        generation_preset=overrides.get("generation_preset"),
        cloud_provider=run.get("cloud_provider"),
        cloud_instance_type=run.get("cloud_instance_type"),
        cost_source=cost.get("source"),
        hourly_rate_usd=cost.get("hourly_rate_usd"),
        capability=run.get("capability", "auto"),
        submitter=metadata.get("submitter"),
        evidence_source=metadata.get("evidence_source"),
        notes=metadata.get("notes"),
        run_config_id=run_config.get("run_config_id") if run_config else None,
        run_config_name=run_config.get("name") if run_config else None,
        run_config_source=run_config_source,
        simulate=simulate,
    )
    return normalize_request_selection(request)


def request_to_dict(request: RunRequest) -> Dict[str, Any]:
    """Serialize a RunRequest into a stable dictionary for hashing and logging."""
    payload = {
        "model": request.model,
        "backend": request.backend,
        "tier": request.tier,
        "capability_suite_ids": request.capability_suite_ids,
        "benchmark_group_ids": request.benchmark_group_ids,
        "benchmark_check_ids": request.benchmark_check_ids,
        "benchmark_shortcut_id": request.benchmark_shortcut_id,
        "quant_artifact": request.quant_artifact,
        "quant_artifact_sha256": request.quant_artifact_sha256,
        "quant_artifact_filename": request.quant_artifact_filename,
        "quant_artifact_revision": request.quant_artifact_revision,
        "backend_image": request.backend_image,
        "llama_cpp_cli_path": request.llama_cpp_cli_path,
        "llama_cpp_server_path": request.llama_cpp_server_path,
        "llama_cpp_perplexity_path": request.llama_cpp_perplexity_path,
        "runtime_selector": request.runtime_selector,
        "quant_artifact_cache_dir": request.quant_artifact_cache_dir,
        "ontology_hints": request.ontology_hints,
        "use_case": request.use_case,
        "deployment_profiles": request.deployment_profiles,
        "execution_mode": request.execution_mode,
        "output_dir": request.output_dir,
        "resume": request.resume,
        "upload": request.upload,
        "backend_flags": request.backend_flags,
        "generation_preset": request.generation_preset,
        "cloud_provider": request.cloud_provider,
        "cloud_instance_type": request.cloud_instance_type,
        "cost_source": request.cost_source,
        "hourly_rate_usd": request.hourly_rate_usd,
        "capability": request.capability,
        "submitter": request.submitter,
        "evidence_source": request.evidence_source,
        "notes": request.notes,
        "run_config_id": request.run_config_id,
        "run_config_name": request.run_config_name,
        "run_config_source": request.run_config_source,
        "simulate": request.simulate,
    }
    # Keep the historical default request shape stable so an upgrade does not
    # invalidate an in-progress bundle. Explicit overrides remain part of the
    # fingerprint and therefore cannot be silently resumed with other counts.
    if request.deployment_warmup_runs is not None:
        payload["deployment_warmup_runs"] = request.deployment_warmup_runs
    if request.deployment_measured_runs is not None:
        payload["deployment_measured_runs"] = request.deployment_measured_runs
    if request.quant_artifact_download_size_bytes is not None:
        payload["quant_artifact_download_size_bytes"] = request.quant_artifact_download_size_bytes
    if request.quant_artifact_source:
        payload["quant_artifact_source"] = dict(request.quant_artifact_source)
    uuids = requested_uuids(request)
    if uuids:
        payload["cuda_device_uuids"] = list(uuids)
    return payload
