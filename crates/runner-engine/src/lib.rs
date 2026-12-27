mod benchmark;
mod errors;
mod events;
mod host_compat;
mod hub_client;
mod paired_token;
mod pairing;
mod profile;
mod runtime_catalog;
mod token_store;
mod worker_protocol;

pub use benchmark::{
    native_first_run_bundle_payload, run_native_first_run, run_native_first_run_with_events,
    validate_native_first_run_input, write_native_first_run_artifact,
    write_native_first_run_bundle_payload, LlamaCppRuntime, NativeCommandRuntime,
    NativeFirstRunArtifact, NativeFirstRunBundleOptions, NativeFirstRunInput,
    NativeFirstRunMetrics, NativeFirstRunResult, NativeFirstRunRuntime, NativeRuntimeOutput,
};
pub use errors::RunnerError;
pub use events::{RunnerEvent, RuntimeInfo};
pub use hub_client::{
    build_hub_json_request, build_run_bundle_upload_request, build_run_claim_request,
    build_run_completion_request, execute_hub_json_request, hub_api_url, send_hub_json_request,
    shared_hub_client, validate_hub_path_id, HubJsonRequest, HubJsonResponse, HubMethod,
};
pub use paired_token::{
    load_paired_token, read_paired_token, same_hub_origin, PairedToken, StoredToken,
};
pub use pairing::{
    build_pairing_redeem_request, complete_pairing_response, pairing_status_payload,
    reset_pairing_state, PairingCompletion, PairingInput, PairingRedeemRequest,
};
pub use profile::{MemoryProfileStore, ProfileStore, RunnerProfile, SanitizedRunnerProfile};
pub use runtime_catalog::{
    activate_runtime_catalog, load_active_runtime_catalog, refresh_runtime_catalog_from_url,
    verify_runtime_catalog, CatalogVersions, RuntimeCatalog, RuntimeCatalogActivation,
    RuntimeCatalogFiles,
};

/// The official Hub: the address that a blank one stands for.
pub const OFFICIAL_HUB_URL: &str = "https://api.infergrade.com";
pub const DEFAULT_RUNTIME_CATALOG_URL: &str = "https://api.infergrade.com/runtime-catalog/";
pub const PINNED_RUNTIME_CATALOG_ROOT: &[u8] =
    include_bytes!("../../../runtime/catalog/signed/root.json");

pub fn default_runtime_catalog_cache_root() -> Result<PathBuf, String> {
    Ok(runtime_cache_root()?.join("llama.cpp").join("catalog"))
}

pub fn refresh_default_runtime_catalog(catalog_url: Option<&str>) -> Result<Value, String> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| "system clock is before Unix epoch".to_string())?
        .as_secs();
    let activation = refresh_runtime_catalog_from_url(
        catalog_url.unwrap_or(DEFAULT_RUNTIME_CATALOG_URL),
        &default_runtime_catalog_cache_root()?,
        PINNED_RUNTIME_CATALOG_ROOT,
        now,
    )?;
    serde_json::to_value(activation)
        .map_err(|error| format!("could not render runtime catalog status: {error}"))
}

pub fn install_active_runtime_catalog_target(
    target_name: &str,
    consent_runtime_build_id: &str,
) -> Result<Value, String> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|_| "system clock is before Unix epoch".to_string())?
        .as_secs();
    let activation = load_active_runtime_catalog(
        &default_runtime_catalog_cache_root()?,
        PINNED_RUNTIME_CATALOG_ROOT,
        now,
    )?;
    install_runtime_catalog_target(
        &activation.catalog,
        target_name,
        consent_runtime_build_id,
        None,
    )
}
pub use token_store::{MemoryTokenStore, TokenStore};
pub use worker_protocol::{
    claim_run_job_payload, runner_heartbeat_payload, runner_register_payload, ClaimRunJobRequest,
    RunnerCapabilities, RunnerHeartbeatRequest, RunnerProtocolEndpoints, RunnerProtocolPingInput,
    RunnerProtocolPingPlan, RunnerProtocolPreview, RunnerProtocolPreviewInput,
    RunnerRegisterRequest,
};

use flate2::read::GzDecoder;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::IpAddr;
use std::path::{Component, Path, PathBuf};
use std::process::Command as StdCommand;
use tar::Archive;
use url::Url;

pub const LLAMA_CPP_RUNTIME_ID: &str = "llama-cpp-homebrew-stable-2026-04";
pub const RUNTIME_MANIFEST_VERSION: &str = "2026-12-19";
pub const WINDOWS_CUDA_PREVIEW_RUNTIME_ID: &str = "llama-cpp-windows-cuda-cli-preview-2026-05";
pub const WINDOWS_CUDA_BINARY_SET: &str = "llama_cpp_windows_cuda_x86_64";
pub const WINDOWS_CUDA_CLAIM_BOUNDARY: &str =
    "Windows/NVIDIA CUDA is preview-only until a pinned, checksummed runtime and full Hub loop are proven.";
pub const RUNTIME_CANDIDATE_MAX_ARCHIVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const RUNTIME_RECEIPT_MAX_FILES: usize = 4096;
const RUNTIME_RECEIPT_MAX_PATH_CHARS: usize = 512;
const RUNTIME_RECEIPT_MAX_FILE_SIZE: u64 = 1_u64 << 50;

fn is_local_http_host(host: &str) -> bool {
    if host == "localhost" {
        return true;
    }
    let address_text = host
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(host);
    address_text
        .parse::<IpAddr>()
        .map(|address| address.is_loopback())
        .unwrap_or(false)
}

/// The URL that a person may shorten, with the scheme and host it stands for.
fn api_url_with_scheme(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        OFFICIAL_HUB_URL.to_string()
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else if trimmed.starts_with("localhost")
        || trimmed.starts_with("127.")
        || trimmed.starts_with("[::1]")
    {
        format!("http://{trimmed}")
    } else {
        format!("https://{trimmed}")
    }
}

pub fn normalize_api_url(raw: &str) -> Result<String, String> {
    let parsed = Url::parse(&api_url_with_scheme(raw)).map_err(|_| {
        "Hub URL is invalid. Use https://api.infergrade.com or a local http://localhost URL."
            .to_string()
    })?;
    let host = parsed
        .host_str()
        .ok_or_else(|| "Hub URL must include a host.".to_string())?
        .to_lowercase();
    match parsed.scheme() {
        "https" => Ok(parsed.to_string()),
        "http" if is_local_http_host(&host) => Ok(parsed.to_string()),
        _ => Err("Hosted Hub URLs must use HTTPS. HTTP is allowed only for localhost or loopback addresses.".to_string()),
    }
}

pub fn preferred_execution_mode() -> &'static str {
    "local_native"
}

pub fn hostname() -> Option<String> {
    env::var("HOSTNAME")
        .or_else(|_| env::var("COMPUTERNAME"))
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub fn desktop_environment() -> Value {
    json!({
        "source": "desktop_rust_supervisor",
        "os": env::consts::OS,
        "arch": env::consts::ARCH,
        "hardware_class": if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            "apple_silicon"
        } else {
            "unknown"
        },
        "execution_mode": preferred_execution_mode(),
    })
}

pub fn runtime_cache_root() -> Result<PathBuf, String> {
    if let Ok(value) = env::var("INFERGRADE_RUNTIME_CACHE_DIR") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .map_err(|_| "Could not resolve a home directory for the runtime cache.".to_string())?;
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("infergrade")
        .join("runtimes"))
}

pub fn selected_llama_cpp_runtime_path() -> Result<PathBuf, String> {
    Ok(runtime_cache_root()?
        .join("llama.cpp")
        .join("selected_runtime.json"))
}

pub fn load_selected_llama_cpp_runtime() -> Value {
    match selected_llama_cpp_runtime_path()
        .ok()
        .and_then(|path| fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    {
        Some(selection) => json!({"status": "selected", "selection": selection}),
        None => json!({"status": "not_selected", "selection": Value::Null}),
    }
}

/// Every managed llama.cpp pin lives in this one file. `binary_release` names
/// the build fresh installs get; `scripts/update_llama_cpp_runtime_pins.py`
/// rewrites the file and `docs/llama_cpp_update_procedure.md` says when.
fn bundled_native_releases() -> Value {
    serde_json::from_str(include_str!(
        "../../../runtime/llama_cpp_native_releases.json"
    ))
    .expect("bundled native runtime manifest must be valid JSON")
}

pub fn managed_llama_cpp_runtime_manifest() -> Value {
    let native = bundled_native_releases();
    json!({
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "runtime_family": "llama.cpp",
        "channels": managed_llama_cpp_runtime_channels(),
        "default_release": native["binary_release"],
        "runtimes": native["runtimes"],
    })
}

pub fn managed_llama_cpp_runtime_channels() -> Value {
    json!({
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "runtime_family": "llama.cpp",
        "channels": [
            {
                "channel": "infergrade_stable",
                "label": "InferGrade Stable",
                "audience": "recovery",
                "default": false,
                "managed_by_infergrade": true,
                "install_policy": "explicit_only",
                "update_policy": "manual_only",
                "provenance_expectation": "Pinned manifest entry with SHA-256 verification. Independent signature verification is not yet available.",
                "evidence_note": "Recommended for native first-run evidence, which remains experimental/informational until stronger trust gates exist.",
            },
            {
                "channel": "reviewed_candidate",
                "label": "Reviewed Candidate",
                "audience": "advanced",
                "default": false,
                "managed_by_infergrade": true,
                "install_policy": "explicit_only",
                "update_policy": "manual_promotion_only",
                "provenance_expectation": "Pinned release asset with SHA-256 verification and named canary evidence; the complete stable gate matrix is not yet satisfied.",
                "evidence_note": "Use for targeted compatibility and dogfood runs. Do not present as InferGrade Stable.",
            },
            {
                "channel": "previous_release",
                "label": "Previous Stable",
                "audience": "recovery",
                "default": false,
                "managed_by_infergrade": true,
                "install_policy": "explicit_only",
                "update_policy": "manual_rollback_only",
                "provenance_expectation": "Pinned historical manifest entry when available.",
                "evidence_note": "Useful for recovery when a stable runtime update regresses.",
            },
            {
                "channel": "upstream_release",
                "label": "Pinned Upstream Release",
                "audience": "default",
                "default": true,
                "managed_by_infergrade": true,
                "install_policy": "explicit_only",
                "update_policy": "manual_only",
                "provenance_expectation": "Bundled official release assets pinned by SHA-256; cross-platform qualification is tracked separately.",
                "evidence_note": "Directional evidence only unless promoted into InferGrade Stable.",
            },
            {
                "channel": "local_binary",
                "label": "Local Binary",
                "audience": "advanced",
                "default": false,
                "managed_by_infergrade": false,
                "install_policy": "user_selected_path_only",
                "update_policy": "not_managed",
                "provenance_expectation": "User-selected local path. InferGrade validates executability but does not verify archive provenance.",
                "evidence_note": "Useful local evidence, not an InferGrade-managed runtime claim.",
            },
            {
                "channel": "experimental",
                "label": "Experimental",
                "audience": "advanced",
                "default": false,
                "managed_by_infergrade": false,
                "install_policy": "explicit_only",
                "update_policy": "manual_only",
                "provenance_expectation": "Requires clear user opt-in and visible warnings.",
                "evidence_note": "Experimental evidence only; never decision-grade by channel alone.",
            },
        ],
    })
}

fn runtime_channel_details(channel: &str) -> Value {
    managed_llama_cpp_runtime_channels()["channels"]
        .as_array()
        .and_then(|channels| {
            channels
                .iter()
                .find(|entry| entry["channel"].as_str() == Some(channel))
                .cloned()
        })
        .unwrap_or_else(|| {
            json!({
                "channel": channel,
                "label": "Unknown Runtime Channel",
                "audience": "unknown",
                "default": false,
                "managed_by_infergrade": false,
                "install_policy": "unknown",
                "update_policy": "manual_review_required",
                "provenance_expectation": "Unknown channel; review runtime provenance before running benchmarks.",
                "evidence_note": "Treat evidence as informational until the runtime channel is understood.",
            })
        })
}

pub fn sanitized_runner_profile(profile: &Value) -> Value {
    json!({
        "api_url": profile.get("api_url").and_then(Value::as_str).unwrap_or(""),
        "runner_id": profile.get("runner_id").and_then(Value::as_str).unwrap_or(""),
        "label": profile.get("label").and_then(Value::as_str).unwrap_or(""),
        "preferred_execution_mode": profile.get("preferred_execution_mode").and_then(Value::as_str).unwrap_or(""),
        "paired_at": profile.get("paired_at").and_then(Value::as_str).unwrap_or(""),
        "expires_at": profile.get("expires_at").and_then(Value::as_str).unwrap_or(""),
        "user": profile.get("user").cloned().unwrap_or(Value::Null),
        "has_access_token": profile.get("access_token").and_then(Value::as_str).map(|token| !token.trim().is_empty()).unwrap_or(false),
    })
}

pub fn ui_pairing_response(mut body: Value, profile: &Value, profile_path: PathBuf) -> Value {
    body["runner_profile"] = sanitized_runner_profile(profile);
    body["profile_path"] = Value::String(profile_path.display().to_string());
    body["next_action"] = Value::String("start_runner".to_string());
    body["commands"] = json!({ "start": "infergrade start" });
    body
}

pub fn profile_string(profile: Option<&Value>, key: &str) -> Option<String> {
    profile
        .and_then(|value| value.get(key))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

pub fn profile_token_available(profile: Option<&Value>) -> bool {
    profile_string(profile, "access_token").is_some()
}

fn profile_api_url_matches(profile: Option<&Value>, api_url: &str) -> bool {
    profile_string(profile, "api_url").is_some_and(|paired| same_hub_origin(&paired, api_url))
}

pub fn build_listener_start_plan(
    api_url: &str,
    typed_token_present: bool,
    profile: Option<&Value>,
    os_token_available: bool,
) -> Result<Value, String> {
    let normalized_api_url = normalize_api_url(api_url)?;
    let profile_available = profile.is_some();
    let profile_has_token = profile_token_available(profile);
    let profile_api_url_matches = profile_api_url_matches(profile, api_url);
    let credential_source = if typed_token_present {
        "typed_input"
    } else if profile_available && os_token_available && profile_api_url_matches {
        "saved_pairing"
    } else if profile_available && os_token_available {
        "api_mismatch"
    } else {
        "missing"
    };
    Ok(json!({
        "api_url": normalized_api_url,
        "runner_id": profile_string(profile, "runner_id").unwrap_or_default(),
        "execution_mode": profile_string(profile, "preferred_execution_mode").unwrap_or_else(|| preferred_execution_mode().to_string()),
        "credential_source": credential_source,
        "can_start": credential_source == "typed_input" || credential_source == "saved_pairing",
        "profile_status": if profile_available { "present" } else { "missing" },
        "profile_api_url_status": if profile_available && profile_api_url_matches { "match" } else if profile_available { "mismatch" } else { "missing" },
        "profile_token_status": if profile_has_token { "present" } else { "missing" },
        "token_status": if os_token_available { "present" } else { "missing" },
    }))
}

pub fn runner_id_from_profile(profile: Option<&Value>) -> String {
    profile_string(profile, "runner_id").unwrap_or_else(|| {
        hostname()
            .map(|host| format!("runner-{host}"))
            .unwrap_or_else(|| "runner-local".to_string())
    })
}

pub fn worker_request_url(api_url: &str, path: &str) -> Result<String, String> {
    hub_api_url(api_url, path).map_err(|error| error.message().to_string())
}

pub fn worker_request_preview(
    api_url: &str,
    path: &str,
    payload: Value,
    token: &str,
) -> Result<Value, String> {
    build_hub_json_request(HubMethod::Post, api_url, path, Some(payload), Some(token))
        .map(|request| request.sanitized_preview())
        .map_err(|error| error.message().to_string())
}

pub fn redact_listener_text(text: &str, sensitive_values: &[String]) -> String {
    let redacted = sensitive_values
        .iter()
        .filter(|value| !value.trim().is_empty())
        .fold(text.to_string(), |redacted, value| {
            redacted.replace(value, "[redacted]")
        });
    // HF login files are resolved inside the Python child, so the supervisor
    // may not know their value. Never forward token-shaped strings to the UI.
    let mut remaining = redacted.as_str();
    let mut output = String::new();
    while let Some(start) = remaining.find("hf_") {
        output.push_str(&remaining[..start]);
        let candidate = &remaining[start..];
        let end = candidate
            .bytes()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == b'_')
            .count();
        output.push_str("[redacted]");
        remaining = &candidate[end..];
    }
    output.push_str(remaining);
    output
}

pub fn redact_worker_text(text: &str, sensitive_values: &[String]) -> String {
    let redacted = redact_listener_text(text, sensitive_values);
    redacted
        .replace("Authorization", "[redacted-header]")
        .replace("authorization", "[redacted-header]")
}

pub fn redact_worker_response(value: Value, sensitive_values: &[String]) -> Value {
    match value {
        Value::String(text) => Value::String(redact_worker_text(&text, sensitive_values)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_worker_response(item, sensitive_values))
                .collect(),
        ),
        Value::Object(entries) => Value::Object(
            entries
                .into_iter()
                .map(|(key, value)| {
                    let normalized_key = key.to_lowercase();
                    let redacted_value = if normalized_key.contains("authorization")
                        || (normalized_key.contains("token") && value.is_string())
                    {
                        Value::String("[redacted]".to_string())
                    } else {
                        redact_worker_response(value, sensitive_values)
                    };
                    (key, redacted_value)
                })
                .collect(),
        ),
        other => other,
    }
}

pub fn pairing_error_detail(payload: &Value) -> Option<&str> {
    payload
        .get("detail")
        .and_then(Value::as_str)
        .or_else(|| payload.pointer("/error/message").and_then(Value::as_str))
        .or_else(|| payload.get("error").and_then(Value::as_str))
}

fn command_probe(program: &str, args: &[&str]) -> Value {
    match StdCommand::new(program).args(args).output() {
        Ok(output) if output.status.success() => {
            let text = String::from_utf8_lossy(if output.stdout.is_empty() {
                &output.stderr
            } else {
                &output.stdout
            })
            .trim()
            .lines()
            .next()
            .unwrap_or("")
            .to_string();
            json!({"status": "found", "program": program, "output": text})
        }
        Ok(output) => json!({
            "status": "error",
            "program": program,
            "detail": String::from_utf8_lossy(&output.stderr).trim().chars().take(300).collect::<String>(),
        }),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            json!({"status": "not_found", "program": program})
        }
        Err(error) => json!({"status": "error", "program": program, "detail": error.to_string()}),
    }
}

pub fn command_version(program: &str) -> Value {
    let probed = command_probe(program, &["--version"]);
    if probed.get("status").and_then(Value::as_str) == Some("found") {
        json!({
            "status": "found",
            "program": program,
            "version": probed.get("output").and_then(Value::as_str).unwrap_or(""),
        })
    } else {
        probed
    }
}

pub fn container_runtime_check(program: &str) -> Value {
    let cli = command_version(program);
    let cli_status = cli.get("status").and_then(Value::as_str).unwrap_or("error");
    let daemon = if cli_status == "found" {
        command_probe(program, &["info"])
    } else {
        json!({"status": cli_status, "program": program})
    };
    let daemon_status = daemon
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("error");
    let available = cli_status == "found" && daemon_status == "found";
    json!({
        "provider": program,
        "status": if available {
            "available"
        } else if cli_status == "found" {
            "daemon_unreachable"
        } else {
            cli_status
        },
        "available": available,
        "cli": cli,
        "daemon": daemon,
        "first_run_required": false,
        "capability": "advanced_sandboxed_benchmarks",
        "message": if available {
            format!("{program} detected. Advanced sandboxed benchmarks can be enabled.")
        } else if cli_status == "found" {
            format!("{program} CLI detected, but the container daemon is not reachable. Native runtime setup can continue; advanced sandboxed benchmarks are disabled.")
        } else {
            format!("{program} not found. Native runtime setup can continue; advanced sandboxed benchmarks are disabled.")
        },
    })
}

pub fn container_runtime_readiness() -> Value {
    let docker = container_runtime_check("docker");
    let podman = container_runtime_check("podman");
    let any_available = docker
        .get("available")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || podman
            .get("available")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    json!({
        "status": if any_available { "available" } else { "not_found" },
        "docker_required_for_first_run": false,
        "first_run_message": "Docker and Podman are optional advanced sandbox providers; they do not gate native first-run setup.",
        "advanced_sandboxed_benchmarks": if any_available { "available" } else { "disabled" },
        "runtimes": {
            "docker": docker,
            "podman": podman,
        },
    })
}

pub fn verified_runtime_download_policy() -> Value {
    let manifest = managed_llama_cpp_runtime_manifest();
    let verifier_status = match manifest["runtimes"].as_array() {
        Some(entries)
            if !entries.is_empty()
                && entries
                    .iter()
                    .all(|entry| verify_runtime_download_manifest(entry).is_ok()) =>
        {
            "ready"
        }
        _ => "unavailable",
    };
    json!({
        "status": "configured",
        "manifest_verifier": verifier_status,
        "requires_explicit_user_action": true,
        "required_fields": [
            "runtime_id",
            "channel",
            "upstream",
            "platform",
            "archive.url",
            "archive.sha256",
            "expected_binaries",
            "rollback_runtime_id"
        ],
        "message": "Runtime downloads require explicit user action and must pass HTTPS, SHA-256, expected-binary, version-smoke, and rollback checks before selection.",
    })
}

pub fn recommended_llama_cpp_runtime() -> Value {
    recommended_runtime_for_host(
        env::consts::OS,
        env::consts::ARCH,
        &preferred_accelerator(),
        &host_compat::detect_host_facts(),
    )
}

/// The accelerator this machine should benchmark with. `INFERGRADE_ACCELERATOR`
/// (`cuda`, `vulkan`, `metal`, `cpu`) overrides detection, e.g. to opt an
/// integrated GPU into Vulkan or to benchmark a GPU machine on its CPU.
fn preferred_accelerator() -> String {
    if let Ok(value) = env::var("INFERGRADE_ACCELERATOR") {
        let value = value.trim().to_ascii_lowercase();
        if matches!(value.as_str(), "cuda" | "vulkan" | "metal" | "cpu") {
            return value;
        }
    }
    if command_version("nvidia-smi")["status"] == "found" {
        "cuda".into()
    } else if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
        "metal".into()
    } else if host_compat::detect_vulkan_gpu_vendor().is_some() {
        "vulkan".into()
    } else {
        "cpu".into()
    }
}

#[cfg(test)]
fn recommended_runtime_for_platform(system: &str, arch: &str, accelerator: &str) -> Value {
    recommended_runtime_for_host(
        system,
        arch,
        accelerator,
        &host_compat::HostFacts::default(),
    )
}

/// First current manifest entry for this platform and accelerator that the host can
/// actually load. A GPU request never falls back to a CPU build on its own:
/// the caller gets the reasons and can opt into CPU explicitly.
fn recommended_runtime_for_host(
    system: &str,
    arch: &str,
    accelerator: &str,
    facts: &host_compat::HostFacts,
) -> Value {
    let manifest = managed_llama_cpp_runtime_manifest();
    let mut rejected = Vec::new();
    for entry in manifest["runtimes"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|entry| {
            entry["platform"]["system"] == system
                && entry["platform"]["arch"] == arch
                && entry["accelerator"] == accelerator
                && entry["channel"] != "previous_release"
        })
    {
        match host_compat::entry_host_incompatibility(entry, facts) {
            None => return entry.clone(),
            Some(reason) => rejected.push(json!({
                "runtime_id": entry["runtime_id"].clone(),
                "reason": reason,
            })),
        }
    }
    let cpu_opt_in = if accelerator == "cpu" {
        ""
    } else {
        ", or set INFERGRADE_ACCELERATOR=cpu to benchmark on the CPU"
    };
    let message = if rejected.is_empty() {
        format!(
            "No managed {accelerator} llama.cpp build is published for {system} {arch}. \
             Select an existing native llama.cpp runtime{cpu_opt_in}."
        )
    } else {
        let reasons = rejected
            .iter()
            .filter_map(|item| item["reason"].as_str())
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "No managed {accelerator} llama.cpp build can run on this machine: {reasons}. \
             Nothing was downloaded. Fix the requirement above, select an existing native llama.cpp runtime{cpu_opt_in}."
        )
    };
    json!({
        "runtime_id": "llama-cpp-native-manual",
        "accelerator": accelerator,
        "platform": {"system": system, "arch": arch},
        "supported_on_this_platform": false,
        "incompatible_builds": rejected,
        "message": message,
    })
}

fn safe_runtime_id(value: Option<&str>) -> Result<String, String> {
    let runtime_id = value
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(LLAMA_CPP_RUNTIME_ID);
    if runtime_id.len() > 120
        || runtime_id == "."
        || runtime_id == ".."
        || !runtime_id
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-'))
    {
        return Err(
            "runtime_id must contain only letters, numbers, dots, underscores, or dashes."
                .to_string(),
        );
    }
    Ok(runtime_id.to_string())
}

fn is_windows_cuda_preview_runtime(runtime_id: &str) -> bool {
    runtime_id == WINDOWS_CUDA_PREVIEW_RUNTIME_ID
}

fn find_program_path(program: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        let candidate = dir.join(program);
        if candidate.is_file() && is_executable_file(&candidate) {
            return Some(candidate);
        }
        if cfg!(windows) {
            let candidate = dir.join(format!("{program}.exe"));
            if candidate.is_file() && is_executable_file(&candidate) {
                return Some(candidate);
            }
        }
    }
    None
}

fn is_executable_file(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        path.is_file()
    }
}

fn validate_existing_runtime_path(
    path: &Path,
    kind: &str,
    required_name: &str,
) -> Result<String, String> {
    if !path.is_file() {
        return Err(format!(
            "{kind} path `{}` does not exist or is not a file.",
            path.display()
        ));
    }
    if !is_executable_file(path) {
        return Err(format!(
            "{kind} path `{}` is not executable. Select a runnable llama.cpp binary.",
            path.display()
        ));
    }
    let canonical = fs::canonicalize(path).map_err(|error| {
        format!(
            "could not resolve {kind} path `{}`: {error}",
            path.display()
        )
    })?;
    validate_llama_cpp_binary(&canonical, kind, required_name)?;
    Ok(canonical.display().to_string())
}

fn validate_llama_cpp_binary(
    path: &Path,
    kind: &str,
    required_name: &str,
) -> Result<String, String> {
    let output = StdCommand::new(path)
        .arg("--version")
        .output()
        .map_err(|error| {
            format!(
                "could not execute {kind} path `{}` with --version: {error}",
                path.display()
            )
        })?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let preview = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("")
        .chars()
        .take(300)
        .collect::<String>();
    if !output.status.success() {
        return Err(format!(
            "{kind} path `{}` did not run successfully with --version. First output: {}",
            path.display(),
            if preview.is_empty() {
                "(none)"
            } else {
                &preview
            }
        ));
    }
    let binary_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("");
    let lower_name = binary_name.to_ascii_lowercase();
    let lower_output = preview.to_ascii_lowercase();
    let expected_name = required_name.to_ascii_lowercase();
    if !lower_name.contains(&expected_name) && !lower_output.contains("llama") {
        return Err(format!(
            "{kind} path `{}` does not look like a llama.cpp `{required_name}` binary.",
            path.display()
        ));
    }
    Ok(preview)
}

fn local_runtime_identity(cli_path: &Path) -> Result<(String, String), String> {
    let cli_sha256 = sha256_file(cli_path)?;
    let version = validate_llama_cpp_binary(cli_path, "llama-cli", "llama-cli")?;
    Ok((
        format!("llama-cpp-local-{cli_sha256}"),
        if version.is_empty() {
            "llama.cpp local binary".to_string()
        } else {
            format!("llama.cpp · {version}")
        },
    ))
}

fn resolve_existing_runtime_binary(
    explicit_path: Option<PathBuf>,
    program: &str,
    kind: &str,
    required: bool,
) -> Result<Option<String>, String> {
    if let Some(path) = explicit_path {
        return validate_existing_runtime_path(&path, kind, program).map(Some);
    }
    if let Some(path) = find_program_path(program) {
        return validate_existing_runtime_path(&path, kind, program).map(Some);
    }
    if required {
        Err(format!(
            "Cannot select existing llama.cpp runtime; missing required {kind} binary. Provide an explicit path instead of relying on PATH."
        ))
    } else {
        Ok(None)
    }
}

fn resolve_optional_sibling_runtime_binary(
    cli: &Path,
    explicit_path: Option<PathBuf>,
    program: &str,
    kind: &str,
    required: bool,
) -> Result<Option<String>, String> {
    if let Some(path) = explicit_path {
        return validate_existing_runtime_path(&path, kind, program).map(Some);
    }
    let Some(parent) = cli.parent() else {
        return Ok(None);
    };
    let candidate = parent.join(program);
    if candidate.is_file() {
        return validate_existing_runtime_path(&candidate, kind, program).map(Some);
    }
    if cfg!(windows) {
        let candidate = parent.join(format!("{program}.exe"));
        if candidate.is_file() {
            return validate_existing_runtime_path(&candidate, kind, program).map(Some);
        }
    }
    if required {
        return Err(format!(
            "Cannot select existing llama.cpp runtime; missing required {kind} binary beside `{}`. Provide an explicit path or select a complete runtime directory.",
            cli.display()
        ));
    }
    Ok(None)
}

pub fn select_existing_llama_cpp_runtime(
    runtime_id: Option<&str>,
    cli_path: Option<PathBuf>,
    server_path: Option<PathBuf>,
    perplexity_path: Option<PathBuf>,
) -> Result<Value, String> {
    let requested_runtime_id = runtime_id.map(str::trim).filter(|value| !value.is_empty());
    let explicit_runtime_id = requested_runtime_id
        .map(|value| safe_runtime_id(Some(value)))
        .transpose()?;
    let windows_cuda_preview = explicit_runtime_id
        .as_deref()
        .map(is_windows_cuda_preview_runtime)
        .unwrap_or(false);
    let cli_program = if cfg!(windows) || windows_cuda_preview {
        "llama-cli.exe"
    } else {
        "llama-cli"
    };
    let server_program = if cfg!(windows) || windows_cuda_preview {
        "llama-server.exe"
    } else {
        "llama-server"
    };
    let perplexity_program = if cfg!(windows) || windows_cuda_preview {
        "llama-perplexity.exe"
    } else {
        "llama-perplexity"
    };
    let cli_path = match cli_path {
        Some(path)
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case("llama.exe")) =>
        {
            let sibling = path.with_file_name("llama-cli.exe");
            if !sibling.is_file() {
                return Err("llama.exe is the standalone launcher. Install the managed runtime, or extract the full official llama.cpp archive and select llama-cli.exe.".into());
            }
            Some(sibling)
        }
        other => other,
    };
    let cli_was_explicit = cli_path.is_some();
    let cli = resolve_existing_runtime_binary(cli_path, cli_program, "llama-cli", true)?
        .ok_or_else(|| "llama-cli selection failed.".to_string())?;
    let cli_path = PathBuf::from(&cli);
    let (derived_runtime_id, derived_version_label) = local_runtime_identity(&cli_path)?;
    let runtime_id = explicit_runtime_id.unwrap_or(derived_runtime_id);
    let server = if cli_was_explicit {
        resolve_optional_sibling_runtime_binary(
            &cli_path,
            server_path,
            server_program,
            "llama-server",
            windows_cuda_preview,
        )?
    } else {
        resolve_existing_runtime_binary(
            server_path,
            server_program,
            "llama-server",
            windows_cuda_preview,
        )?
    };
    let perplexity = if cli_was_explicit {
        resolve_optional_sibling_runtime_binary(
            &cli_path,
            perplexity_path,
            perplexity_program,
            "llama-perplexity",
            windows_cuda_preview,
        )?
    } else {
        resolve_existing_runtime_binary(
            perplexity_path,
            perplexity_program,
            "llama-perplexity",
            windows_cuda_preview,
        )?
    };
    let mut selection = json!({
        "runtime_id": runtime_id,
        "backend": "llama.cpp",
        "version_label": derived_version_label,
        "runtime_identity_basis": if requested_runtime_id.is_some() { "explicit_runtime_id" } else { "cli_sha256" },
        "source": "selected_existing",
        "channel": "local_binary",
        "provenance": "User-selected existing llama.cpp binary. No runtime download or install command was run by InferGrade.",
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "binaries": {
            "cli": cli,
            "server": server,
            "perplexity": perplexity,
        },
        "selected_at_platform": {
            "system": env::consts::OS,
            "machine": env::consts::ARCH,
        },
    });
    if windows_cuda_preview {
        selection["version_label"] = Value::String("Windows CUDA CLI preview".to_string());
        selection["binary_set"] = Value::String(WINDOWS_CUDA_BINARY_SET.to_string());
        selection["support_tier"] = Value::String("preview".to_string());
        selection["checksum"] = Value::Null;
        selection["checksum_verified"] = Value::Bool(false);
        selection["expected_binaries"] =
            json!(["llama-cli.exe", "llama-server.exe", "llama-perplexity.exe"]);
        selection["claim_boundary"] = Value::String(WINDOWS_CUDA_CLAIM_BOUNDARY.to_string());
        selection["selection_warning"] = Value::String(WINDOWS_CUDA_CLAIM_BOUNDARY.to_string());
    }
    let path = selected_llama_cpp_runtime_path()?;
    let parent = path.parent().ok_or_else(|| {
        format!(
            "could not resolve selected runtime directory for `{}`",
            path.display()
        )
    })?;
    fs::create_dir_all(parent).map_err(|error| {
        format!(
            "could not create selected runtime directory `{}`: {error}",
            parent.display()
        )
    })?;
    let body = serde_json::to_string_pretty(&selection)
        .map_err(|error| format!("could not serialize selected runtime: {error}"))?;
    fs::write(&path, format!("{body}\n")).map_err(|error| {
        format!(
            "could not write selected runtime `{}`: {error}",
            path.display()
        )
    })?;
    Ok(json!({
        "status": "selected",
        "selection": selection,
        "path": path.display().to_string(),
        "message": "Existing llama.cpp runtime selected. No download or install command was run.",
    }))
}

pub fn llama_cpp_runtime_plan(selected_runtime: Value) -> Value {
    let cli = command_version("llama-cli");
    let server = command_version("llama-server");
    let selected_cli_available = selected_runtime
        .pointer("/selection/binaries/cli")
        .and_then(Value::as_str)
        .map(Path::new)
        .map(Path::is_file)
        .unwrap_or(false);
    let runtime_available =
        cli.get("status").and_then(Value::as_str) == Some("found") || selected_cli_available;
    json!({
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "runtime_family": "llama.cpp",
        "recommended_runtime": recommended_llama_cpp_runtime(),
        "download_policy": verified_runtime_download_policy(),
        "selected_runtime": selected_runtime,
        "detected_binaries": {
            "cli": cli,
            "server": server,
            "perplexity": command_version("llama-perplexity"),
        },
        "native_runtime_status": if runtime_available { "available" } else { "missing" },
        "message": if runtime_available {
            "llama.cpp binaries are available. Review provenance before running benchmark jobs."
        } else {
            "No install command was run. Select or install a native llama.cpp runtime before the first local benchmark."
        },
    })
}

fn build_number(tag: Option<&str>) -> Option<u64> {
    tag?.strip_prefix('b')?.parse().ok()
}

/// The accelerator a managed selection was built for. Signed-catalog and older
/// selections do not record one: use the manifest entry with the same id, then
/// Metal on Apple Silicon, where every managed build uses it. Otherwise unknown.
fn managed_selection_accelerator(selection: &Value) -> Option<String> {
    if let Some(accelerator) = selection["accelerator"].as_str() {
        return Some(accelerator.to_string());
    }
    let manifest = managed_llama_cpp_runtime_manifest();
    let known = manifest["runtimes"].as_array().and_then(|entries| {
        entries
            .iter()
            .find(|entry| entry["runtime_id"] == selection["runtime_id"])
            .and_then(|entry| entry["accelerator"].as_str())
    });
    let platform = &selection["selected_at_platform"];
    known
        .or_else(|| {
            (platform["system"] == "macos" && platform["machine"] == "aarch64").then_some("metal")
        })
        .map(str::to_string)
}

/// Says whether a newer pinned build is waiting. Only a runtime InferGrade
/// installed itself is compared: a binary the user chose is never called old.
/// `current_build` returns the pinned build for an accelerator on this host.
/// The selection's own accelerator is used, not the detected one, so a missing
/// `nvidia-smi` cannot turn an update into a move from GPU to CPU.
/// This never downloads or switches anything.
fn llama_cpp_runtime_update(selected: &Value, current_build: impl Fn(&str) -> Value) -> Value {
    let selection = &selected["selection"];
    if selected["status"] != "selected" || selection["source"] != "managed_download" {
        return json!({"status": "not_applicable"});
    }
    let Some(accelerator) = managed_selection_accelerator(selection) else {
        return json!({"status": "unknown"});
    };
    let recommended = current_build(&accelerator);
    let tag = selection
        .pointer("/upstream/tag")
        .or_else(|| selection.pointer("/upstream/release"))
        .and_then(Value::as_str);
    let recommended_tag = recommended.pointer("/upstream/tag").and_then(Value::as_str);
    match (build_number(tag), build_number(recommended_tag)) {
        (Some(current), Some(latest)) if current < latest => json!({
            "status": "available",
            "selected_runtime_id": selection["runtime_id"],
            "recommended_runtime_id": recommended["runtime_id"],
            "command": format!(
                "infergrade-runner runtime install --runtime-id {}",
                recommended["runtime_id"].as_str().unwrap_or_default()
            ),
            "message": format!(
                "A newer llama.cpp is ready: {} (you have {}). Newer models may not open until you install it. Your current build stays available for rollback.",
                recommended["version_label"].as_str().unwrap_or("pinned build"),
                selection["version_label"].as_str().unwrap_or("an older build"),
            ),
        }),
        (Some(_), Some(_)) => json!({"status": "current"}),
        _ => json!({"status": "unknown"}),
    }
}

pub fn llama_cpp_runtime_status() -> Value {
    let selected_runtime = load_selected_llama_cpp_runtime();
    let mut selected_status = selected_runtime.clone();
    let selected_cli_path = selected_runtime
        .pointer("/selection/binaries/cli")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if selected_runtime.get("status").and_then(Value::as_str) == Some("selected") {
        match selected_cli_path {
            Some(path) if Path::new(path).is_file() => {}
            Some(path) => {
                selected_status["status"] = Value::String("stale".to_string());
                selected_status["recovery"] = json!({
                    "message": "Select a valid runtime or reinstall the managed runtime before running native first-run.",
                    "stale_path": path,
                });
            }
            None => {
                selected_status["status"] = Value::String("invalid".to_string());
                selected_status["recovery"] = json!({
                    "message": "The selected runtime record is missing binaries.cli. Select a valid runtime before running native first-run.",
                });
            }
        }
    }
    let mut plan = llama_cpp_runtime_plan(selected_status.clone());
    plan["managed_runtime_manifest"] = managed_llama_cpp_runtime_manifest();
    plan["selected_runtime"] = selected_status.clone();
    if selected_status
        .get("selection")
        .map(|selection| !selection.is_null())
        .unwrap_or(false)
    {
        let selected_channel = selected_status
            .pointer("/selection/channel")
            .and_then(Value::as_str)
            .unwrap_or("local_binary");
        plan["selected_channel"] = runtime_channel_details(selected_channel);
    } else {
        plan["selected_channel"] = json!({
            "channel": "not_selected",
            "label": "No Runtime Selected",
            "audience": "default",
            "default": false,
            "managed_by_infergrade": false,
            "install_policy": "select_or_install_required",
            "update_policy": "not_applicable",
            "provenance_expectation": "No runtime has been selected yet.",
            "evidence_note": "No native-first-run evidence can be produced until a runtime is selected or installed.",
        });
    }
    plan["runtime_update"] = llama_cpp_runtime_update(&selected_status, |accelerator| {
        recommended_runtime_for_host(
            env::consts::OS,
            env::consts::ARCH,
            accelerator,
            &host_compat::detect_host_facts(),
        )
    });
    plan["runtime_channels"] = managed_llama_cpp_runtime_channels();
    plan["update_policy"] = json!({
        "automatic_updates": false,
        "message": "Runtime updates are manual. InferGrade will not silently download, upgrade, or switch llama.cpp runtimes.",
    });
    if selected_status.get("status").and_then(Value::as_str) == Some("stale") {
        plan["native_runtime_status"] = Value::String("missing".to_string());
        plan["recovery"] = selected_status["recovery"].clone();
        plan["message"] = Value::String(
            "Selected llama.cpp runtime is missing. Select a valid runtime before the first local benchmark."
                .to_string(),
        );
    }
    plan
}

pub fn build_support_summary(
    app_version: Option<&str>,
    pairing_status: Value,
    first_run_artifact: Option<Value>,
    recent_errors: &[String],
) -> Value {
    let runtime_status = llama_cpp_runtime_status();
    let selected_runtime = runtime_status
        .get("selected_runtime")
        .cloned()
        .unwrap_or(Value::Null);
    let selected_channel = runtime_status
        .get("selected_channel")
        .cloned()
        .unwrap_or(Value::Null);
    let selected_selection = selected_runtime.get("selection").unwrap_or(&Value::Null);
    let first_run_status = support_first_run_status(first_run_artifact.as_ref());
    let pairing = redact_support_value(pairing_status);
    // Log lines can contain arbitrary model traffic. Only report their count.
    let error_count = recent_errors
        .iter()
        .filter(|line| !line.trim().is_empty())
        .count();
    json!({
        "export_kind": "infergrade_runner_support_summary_v1",
        "secrets_excluded": true,
        "app_version": app_version.unwrap_or(env!("CARGO_PKG_VERSION")),
        "runner_engine_version": env!("CARGO_PKG_VERSION"),
        "runtime": {
            "family": "llama.cpp",
            "native_runtime_status": runtime_status.get("native_runtime_status").cloned().unwrap_or(Value::Null),
            "selected_runtime_status": selected_runtime.get("status").cloned().unwrap_or(Value::Null),
            "selected_runtime_id": selected_selection.get("runtime_id").cloned().unwrap_or(Value::Null),
            "selected_channel": {"channel": selected_channel.get("channel")},
            "runtime_path_present": selected_selection.pointer("/binaries/cli").is_some(),
        },
        "pairing": pairing,
        "first_run": first_run_status,
        "recent_error_count": error_count,
        "next_actions": support_next_actions(&runtime_status, first_run_artifact.as_ref()),
        "privacy": {
            "browser_visible_tokens": false,
            "excluded": [
                "runner tokens",
                "upload tokens",
                "bearer tokens",
                "authorization headers",
                "pairing codes"
            ],
        },
    })
}

fn support_first_run_status(first_run_artifact: Option<&Value>) -> Value {
    let Some(payload) = first_run_artifact else {
        return json!({
            "status": "not_provided",
            "upload_status": "unknown",
            "message": "No first-run artifact was provided for this support summary.",
        });
    };
    let uploaded = payload
        .pointer("/upload/uploaded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let upload_status = if uploaded {
        "succeeded"
    } else if payload.get("upload").is_some() {
        "not_uploaded_or_failed"
    } else {
        "not_attempted"
    };
    json!({
        "status": redact_support_value(payload.pointer("/result/status").cloned().unwrap_or_else(|| Value::String("completed_or_unknown".to_string()))),
        "evidence_kind": redact_support_value(payload.pointer("/result/evidence_kind").cloned().unwrap_or(Value::Null)),
        "artifact_path": "[redacted]",
        "bundle_artifact_path": "[redacted]",
        "upload_status": upload_status,
        "upload_reason": redact_support_value(payload.pointer("/upload/reason").cloned().unwrap_or(Value::Null)),
        "run_id": redact_support_value(payload.pointer("/upload/run_id").cloned().unwrap_or(Value::Null)),
        "bundle_id": redact_support_value(payload.pointer("/upload/bundle_id").cloned().unwrap_or(Value::Null)),
        "message": if uploaded {
            "Local first-run completed and upload succeeded."
        } else {
            "Local first-run artifact is available; upload can be retried after pairing and Hub handoff are healthy."
        },
    })
}

fn support_next_actions(runtime_status: &Value, first_run_artifact: Option<&Value>) -> Value {
    let mut actions = Vec::new();
    match runtime_status
        .get("native_runtime_status")
        .and_then(Value::as_str)
    {
        Some("available") => {}
        _ => actions.push(json!({
            "area": "runtime",
            "action": "install_or_select_runtime",
            "message": "Install the recommended managed runtime or select a runnable llama.cpp binary before running native first-run.",
        })),
    }
    if runtime_status
        .pointer("/selected_runtime/status")
        .and_then(Value::as_str)
        == Some("stale")
    {
        actions.push(json!({
            "area": "runtime",
            "action": "repair_stale_selection",
            "message": "The selected runtime path is stale. Reinstall the managed runtime or select an existing llama.cpp binary.",
        }));
    }
    match first_run_artifact {
        None => actions.push(json!({
            "area": "first_run",
            "action": "run_native_first_benchmark",
            "message": "Run the native first benchmark after pairing, runtime selection, and model selection are ready.",
        })),
        Some(payload)
            if payload
                .pointer("/upload/uploaded")
                .and_then(Value::as_bool)
                .unwrap_or(false) => {}
        Some(_) => actions.push(json!({
            "area": "upload",
            "action": "retry_upload",
            "message": "A local first-run artifact exists. Retry upload after confirming the machine is paired with Hub.",
        })),
    }
    Value::Array(actions)
}

pub fn redact_support_value(value: Value) -> Value {
    match value {
        Value::Object(entries) => {
            let mut result = serde_json::Map::new();
            for (key, item) in entries {
                let safe = match key.as_str() {
                    "profile" | "token" if item.is_object() => redact_support_value(item),
                    "status" | "progress" if item.is_string() => redact_support_value(item),
                    "prompt_tokens" | "completion_tokens" if item.is_u64() => item,
                    "access_token" => json!("[redacted]"),
                    _ => continue,
                };
                result.insert(key, safe);
            }
            Value::Object(result)
        }
        Value::String(text) => {
            if text.len() > 256 {
                return json!("[redacted]");
            }
            let safe = redact_support_text(&text);
            let label = safe.len() <= 96
                && safe
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.-".contains(&b));
            if label || safe.split_whitespace().all(|part| part == "[redacted]") {
                Value::String(safe)
            } else {
                json!("[redacted]")
            }
        }
        Value::Null => Value::Null,
        _ => json!("[redacted]"),
    }
}

pub fn redact_support_text(text: &str) -> String {
    // A header or signed URL can contain several tokens. Drop the whole diagnostic.
    let lower = text.to_ascii_lowercase();
    let has_header = lower.match_indices(':').any(|(index, _)| {
        let part = &lower[..index];
        let name = part.trim_end();
        name.ends_with("cookie") || name.ends_with("authorization")
    });
    if has_header
        || ((lower.contains("https://") || lower.contains("http://"))
            && ["signature=", "credential=", "signed=", "token="]
                .iter()
                .any(|marker| lower.contains(marker)))
    {
        return "[redacted]".to_string();
    }
    let mut redact_next = false;
    text.split_whitespace()
        .map(|part| {
            if redact_next {
                redact_next = false;
                return "[redacted]".to_string();
            }
            let lower = part.to_lowercase();
            let upper = part.to_uppercase();
            let embedded_redacted = redact_embedded_support_patterns(part);
            if embedded_redacted != part {
                return embedded_redacted;
            }
            if lower.starts_with("bearer")
                || lower.starts_with("qbhr_")
                || lower.starts_with("igrt_")
                || lower.starts_with("igrp_")
                || lower.starts_with("igrp-")
                || upper.starts_with("IGRP-")
            {
                if lower == "bearer" || lower.ends_with("bearer") {
                    redact_next = true;
                }
                "[redacted]".to_string()
            } else {
                part.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn redact_embedded_support_patterns(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut redacted = String::with_capacity(text.len());
    let mut index = 0;
    while index < bytes.len() {
        let suffix = text[index..].to_lowercase();
        if ["qbhr_", "igrt_", "igrp_", "igrp-"]
            .iter()
            .any(|prefix| suffix.starts_with(prefix))
        {
            redacted.push_str("[redacted]");
            index += sensitive_pattern_len(&bytes[index..]);
            continue;
        }
        let ch = text[index..]
            .chars()
            .next()
            .expect("index is always within string");
        redacted.push(ch);
        index += ch.len_utf8();
    }
    redacted
}

fn sensitive_pattern_len(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .take_while(|byte| byte.is_ascii_alphanumeric() || **byte == b'_' || **byte == b'-')
        .count()
}

pub fn verify_runtime_download_manifest(entry: &Value) -> Result<(), String> {
    let runtime_id = entry
        .get("runtime_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if runtime_id.is_empty() {
        return Err("runtime_id is required".to_string());
    }
    for key in ["channel", "backend", "rollback_runtime_id"] {
        if entry
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            return Err(format!("{key} is required"));
        }
    }
    if !entry.get("upstream").is_some_and(Value::is_object) {
        return Err("upstream metadata is required".to_string());
    }
    if !entry.get("platform").is_some_and(Value::is_object) {
        return Err("platform metadata is required".to_string());
    }
    let archive_url = entry
        .pointer("/archive/url")
        .and_then(Value::as_str)
        .or_else(|| entry.get("archive_url").and_then(Value::as_str))
        .unwrap_or("")
        .trim();
    let url = Url::parse(archive_url).map_err(|_| "archive.url must be a valid HTTPS URL")?;
    if url.scheme() != "https" {
        return Err("archive.url must use HTTPS".to_string());
    }
    let signature_url = entry
        .pointer("/archive/signature_url")
        .and_then(Value::as_str)
        .or_else(|| entry.get("signature_url").and_then(Value::as_str))
        .unwrap_or("")
        .trim();
    if !signature_url.is_empty() {
        let url = Url::parse(signature_url)
            .map_err(|_| "archive.signature_url must be a valid HTTPS URL")?;
        if url.scheme() != "https" {
            return Err("archive.signature_url must use HTTPS".to_string());
        }
    }
    let sha256 = entry
        .pointer("/archive/sha256")
        .and_then(Value::as_str)
        .or_else(|| entry.get("sha256").and_then(Value::as_str))
        .unwrap_or("")
        .trim();
    if sha256.len() != 64 || !sha256.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err("sha256 must be a 64-character hex digest".to_string());
    }
    let binaries = entry
        .get("expected_binaries")
        .and_then(Value::as_array)
        .ok_or_else(|| "expected_binaries must list required runtime binaries".to_string())?;
    let has_binary = |name: &str| {
        binaries
            .iter()
            .any(|item| item.as_str().map(|value| value == name).unwrap_or(false))
    };
    let cli_name = entry
        .pointer("/binary_names/cli")
        .and_then(Value::as_str)
        .unwrap_or("llama-cli");
    let server_name = entry
        .pointer("/binary_names/server")
        .and_then(Value::as_str)
        .unwrap_or("llama-server");
    if !has_binary(cli_name) || !has_binary(server_name) {
        return Err(format!(
            "expected_binaries must include declared cli `{cli_name}` and server `{server_name}`"
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ManagedRuntimeInstallOptions {
    pub runtime_id: Option<String>,
    pub archive_bytes: Option<Vec<u8>>,
}

/// Validate a maintainer-local runtime candidate before materializing it into an
/// isolated cache. This does not authenticate signed catalog metadata and must
/// not be used to promote a runtime or alter the normal user runtime cache.
pub fn validate_runtime_candidate_materialization(
    entry: &Value,
    consent_archive_sha256: &str,
    runtime_cache_dir: &Path,
) -> Result<(), String> {
    verify_runtime_download_manifest(entry)?;

    let channel = entry.get("channel").and_then(Value::as_str).unwrap_or("");
    if !matches!(channel, "reviewed_candidate" | "upstream_release") {
        return Err(
            "candidate materialization accepts only reviewed_candidate or upstream_release entries"
                .to_string(),
        );
    }
    if entry
        .get("catalog_assertion")
        .is_some_and(|assertion| !assertion.is_null())
    {
        return Err(
            "candidate materialization cannot authenticate catalog_assertion metadata".to_string(),
        );
    }

    let system = entry
        .pointer("/platform/system")
        .and_then(Value::as_str)
        .unwrap_or("");
    let arch = entry
        .pointer("/platform/arch")
        .and_then(Value::as_str)
        .unwrap_or("");
    if system != env::consts::OS || arch != env::consts::ARCH {
        return Err(format!(
            "candidate platform {system}/{arch} does not match this host {}/{}",
            env::consts::OS,
            env::consts::ARCH
        ));
    }

    if entry.pointer("/archive/format").and_then(Value::as_str) != Some("tar.gz") {
        return Err("candidate materialization currently accepts only tar.gz archives".to_string());
    }
    let archive_size = entry
        .pointer("/archive/size_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| "candidate archive.size_bytes is required".to_string())?;
    if archive_size == 0 || archive_size > RUNTIME_CANDIDATE_MAX_ARCHIVE_BYTES {
        return Err(format!(
            "candidate archive size must be between 1 and {RUNTIME_CANDIDATE_MAX_ARCHIVE_BYTES} bytes"
        ));
    }

    let consent = consent_archive_sha256.trim();
    if consent.len() != 64 || !consent.chars().all(|ch| ch.is_ascii_hexdigit()) {
        return Err("consent archive sha256 must be a 64-character hex digest".to_string());
    }
    let expected_sha256 = runtime_archive_sha256(entry)?;
    if !consent.eq_ignore_ascii_case(expected_sha256) {
        return Err(format!(
            "candidate archive consent mismatch: expected {expected_sha256}, got {consent}"
        ));
    }

    if runtime_cache_dir.as_os_str().is_empty() {
        return Err("runtime cache directory is required".to_string());
    }
    match fs::symlink_metadata(runtime_cache_dir) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err("runtime cache directory must not be a symlink".to_string());
            }
            if !metadata.is_dir() {
                return Err("runtime cache path must be a directory".to_string());
            }
            if fs::read_dir(runtime_cache_dir)
                .map_err(|error| format!("could not inspect runtime cache directory: {error}"))?
                .next()
                .is_some()
            {
                return Err(
                    "runtime cache directory must be empty for candidate materialization"
                        .to_string(),
                );
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "could not inspect runtime cache directory `{}`: {error}",
                runtime_cache_dir.display()
            ))
        }
    }
    Ok(())
}

fn managed_llama_cpp_runtime_entry(runtime_id: Option<&str>) -> Result<Value, String> {
    let manifest = managed_llama_cpp_runtime_manifest();
    let runtimes = manifest["runtimes"]
        .as_array()
        .ok_or_else(|| "managed runtime manifest is missing runtimes".to_string())?;
    let recommended = recommended_llama_cpp_runtime();
    if runtime_id.is_none() && recommended.get("archive").is_none() {
        return Err(recommended["message"]
            .as_str()
            .unwrap_or("No managed runtime for this platform")
            .to_string());
    }
    let runtime_id = runtime_id
        .or_else(|| recommended["runtime_id"].as_str())
        .ok_or("No managed runtime for this platform")?;
    runtimes
        .iter()
        .find(|entry| entry["runtime_id"].as_str() == Some(runtime_id))
        .cloned()
        .ok_or_else(|| format!("unknown managed llama.cpp runtime: {runtime_id}"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    let mut file = fs::File::open(path)
        .map_err(|error| format!("could not open runtime file `{}`: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| {
            format!("could not hash runtime file `{}`: {error}", path.display())
        })?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn runtime_file_mode(path: &Path) -> Result<u32, String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path)
            .map(|metadata| metadata.permissions().mode() & 0o777)
            .map_err(|error| {
                format!(
                    "could not inspect runtime file `{}`: {error}",
                    path.display()
                )
            })
    }
    #[cfg(not(unix))]
    {
        fs::metadata(path).map(|_| 0).map_err(|error| {
            format!(
                "could not inspect runtime file `{}`: {error}",
                path.display()
            )
        })
    }
}

fn runtime_builds_root() -> Result<PathBuf, String> {
    Ok(runtime_cache_root()?.join("llama.cpp").join("builds"))
}

fn runtime_build_root(runtime_build_id: &str) -> Result<PathBuf, String> {
    if runtime_build_id.len() != 64
        || !runtime_build_id
            .chars()
            .all(|character| character.is_ascii_hexdigit())
    {
        return Err("runtime_build_id must be a 64-character hex digest".to_string());
    }
    Ok(runtime_builds_root()?.join(runtime_build_id))
}

fn collect_runtime_files(root: &Path, files: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries = fs::read_dir(root)
        .map_err(|error| {
            format!(
                "could not scan runtime package `{}`: {error}",
                root.display()
            )
        })?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| {
            format!(
                "could not scan runtime package `{}`: {error}",
                root.display()
            )
        })?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        let link_metadata = fs::symlink_metadata(&path).map_err(|error| {
            format!(
                "could not inspect runtime package path `{}`: {error}",
                path.display()
            )
        })?;
        if link_metadata.file_type().is_symlink() {
            let target_metadata = fs::metadata(&path).map_err(|error| {
                format!(
                    "could not inspect runtime package symlink `{}`: {error}",
                    path.display()
                )
            })?;
            if target_metadata.is_dir() {
                return Err(format!(
                    "managed runtime package contains an unsupported directory symlink `{}`",
                    path.display()
                ));
            }
            if target_metadata.is_file() {
                files.push(path);
            }
        } else if link_metadata.is_dir() {
            collect_runtime_files(&path, files)?;
        } else if link_metadata.is_file() {
            files.push(path);
        }
    }
    Ok(())
}

fn runtime_build_identity(
    package_root: &Path,
    roles: &[(&str, &Path)],
) -> Result<(String, Value), String> {
    runtime_build_identity_for_platform(package_root, roles, env::consts::OS, env::consts::ARCH)
}

fn runtime_build_identity_for_platform(
    package_root: &Path,
    roles: &[(&str, &Path)],
    system: &str,
    arch: &str,
) -> Result<(String, Value), String> {
    let canonical_root = fs::canonicalize(package_root).map_err(|error| {
        format!(
            "could not canonicalize runtime package `{}`: {error}",
            package_root.display()
        )
    })?;
    let mut roles_by_path: BTreeMap<PathBuf, Vec<String>> = BTreeMap::new();
    for (role, path) in roles {
        let canonical = fs::canonicalize(path).map_err(|error| {
            format!(
                "could not canonicalize runtime role `{}`: {error}",
                path.display()
            )
        })?;
        roles_by_path
            .entry(canonical)
            .or_default()
            .push((*role).to_string());
    }
    let mut paths = Vec::new();
    collect_runtime_files(package_root, &mut paths)?;
    if paths.is_empty() || paths.len() > RUNTIME_RECEIPT_MAX_FILES {
        return Err(format!(
            "managed runtime package must contain between 1 and {} files",
            RUNTIME_RECEIPT_MAX_FILES
        ));
    }
    let mut file_values = Vec::new();
    let mut present_roles = Vec::new();
    for path in paths {
        let canonical = fs::canonicalize(&path).map_err(|error| {
            format!(
                "could not canonicalize runtime file `{}`: {error}",
                path.display()
            )
        })?;
        if canonical != canonical_root && !canonical.starts_with(&canonical_root) {
            return Err("runtime package contains a file outside its immutable root".to_string());
        }
        let relative = path
            .strip_prefix(package_root)
            .map_err(|error| format!("could not relativize runtime file: {error}"))?
            .to_string_lossy()
            .replace('\\', "/");
        if relative.is_empty() || relative.chars().count() > RUNTIME_RECEIPT_MAX_PATH_CHARS {
            return Err(format!(
                "managed runtime package path exceeds the {}-character receipt limit",
                RUNTIME_RECEIPT_MAX_PATH_CHARS
            ));
        }
        let metadata = fs::metadata(&canonical).map_err(|error| {
            format!(
                "could not inspect runtime file `{}`: {error}",
                canonical.display()
            )
        })?;
        if metadata.len() > RUNTIME_RECEIPT_MAX_FILE_SIZE {
            return Err(
                "managed runtime package contains a file too large for a receipt".to_string(),
            );
        }
        let mut file_roles = roles_by_path.get(&canonical).cloned().unwrap_or_default();
        file_roles.sort();
        present_roles.extend(file_roles.iter().cloned());
        let mut record = BTreeMap::new();
        record.insert("kind", json!("regular"));
        record.insert("mode", json!(runtime_file_mode(&canonical)?));
        record.insert("relative_path", json!(relative));
        record.insert("sha256", json!(sha256_file(&canonical)?));
        record.insert("size_bytes", json!(metadata.len()));
        file_values.push(json!(record));
    }
    if file_values.is_empty() {
        return Err("managed runtime package is empty".to_string());
    }
    for (role, _) in roles {
        if !present_roles.iter().any(|present| present == role) {
            return Err(format!("managed runtime package omitted role `{role}`"));
        }
    }
    let mut platform = BTreeMap::new();
    platform.insert("arch", json!(arch));
    platform.insert("system", json!(system));
    let mut identity = BTreeMap::new();
    identity.insert("content_scope", json!("managed_package"));
    identity.insert("files", json!(file_values));
    identity.insert("identity_version", json!("infergrade_runtime_build_v1"));
    identity.insert("platform", json!(platform));
    identity.insert("runtime_family", json!("llama.cpp"));
    identity.insert("runtime_interface", json!("llama_cpp_cli_server_v1"));
    let identity_value = json!(identity);
    Ok((
        runtime_build_id_from_identity(&identity_value)?,
        identity_value,
    ))
}

fn runtime_build_id_from_identity(identity: &Value) -> Result<String, String> {
    let canonical = serde_json::to_vec(identity)
        .map_err(|error| format!("could not serialize runtime build identity: {error}"))?;
    Ok(sha256_hex(&canonical))
}

fn managed_runtime_install_root(runtime_id: &str) -> Result<PathBuf, String> {
    Ok(runtime_cache_root()?
        .join("llama.cpp")
        .join("managed")
        .join(runtime_id))
}

fn runtime_archive_url(entry: &Value) -> Result<&str, String> {
    entry
        .pointer("/archive/url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "managed runtime manifest is missing archive.url".to_string())
}

fn runtime_archive_sha256(entry: &Value) -> Result<&str, String> {
    entry
        .pointer("/archive/sha256")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "managed runtime manifest is missing archive.sha256".to_string())
}

/// Maximum size we accept when downloading a managed runtime archive.
/// Sized for the portable Linux CUDA archive, 825 MB at v1.2.0 and growing with
/// each release. Each download is also held to its own pinned size and SHA-256,
/// and expanded archives are separately bounded before selection.
pub const MAX_MANAGED_RUNTIME_ARCHIVE_BYTES: u64 = 1024 * 1024 * 1024;

fn fetch_runtime_archive(url: &str) -> Result<Vec<u8>, String> {
    let mut response = reqwest::blocking::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(15))
        .timeout(std::time::Duration::from_secs(300))
        .build()
        .map_err(|error| format!("could not initialize runtime downloader: {error}"))?
        .get(url)
        .send()
        .map_err(|error| format!("could not download managed runtime archive: {error}"))?;
    if !response.status().is_success() {
        return Err(format!(
            "managed runtime archive download failed with HTTP {}",
            response.status()
        ));
    }
    if let Some(declared) = response.content_length() {
        if declared > MAX_MANAGED_RUNTIME_ARCHIVE_BYTES {
            return Err(format!(
                "managed runtime archive declares {} bytes, exceeding the {}-byte cap",
                declared, MAX_MANAGED_RUNTIME_ARCHIVE_BYTES
            ));
        }
    }
    let mut bytes: Vec<u8> = Vec::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|error| format!("could not read managed runtime archive: {error}"))?;
        if read == 0 {
            break;
        }
        if (bytes.len() as u64).saturating_add(read as u64) > MAX_MANAGED_RUNTIME_ARCHIVE_BYTES {
            return Err(format!(
                "managed runtime archive exceeded the {}-byte cap during download",
                MAX_MANAGED_RUNTIME_ARCHIVE_BYTES
            ));
        }
        bytes.extend_from_slice(&buffer[..read]);
    }
    Ok(bytes)
}

#[cfg(unix)]
fn set_executable_if_needed(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    let mut permissions = fs::metadata(path)
        .map_err(|error| format!("could not read `{}` permissions: {error}", path.display()))?
        .permissions();
    permissions.set_mode(permissions.mode() | 0o755);
    fs::set_permissions(path, permissions)
        .map_err(|error| format!("could not mark `{}` executable: {error}", path.display()))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_executable_if_needed(_path: &Path) -> Result<(), String> {
    Ok(())
}

fn reject_archive_symlink_parents(destination: &Path, output: &Path) -> Result<(), String> {
    let mut ancestor = output.parent();
    while let Some(parent) = ancestor {
        if parent == destination {
            break;
        }
        if fs::symlink_metadata(parent).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err("managed runtime archive contains a symlink parent".into());
        }
        ancestor = parent.parent();
    }
    Ok(())
}

fn safe_extract_runtime_archive(
    bytes: &[u8],
    destination: &Path,
    format: &str,
) -> Result<(), String> {
    if format == "tar.gz" {
        return safe_extract_targz(bytes, destination);
    }
    if format != "zip" {
        return Err("Unsupported managed archive format".into());
    }
    fs::create_dir_all(destination).map_err(|e| e.to_string())?;
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| e.to_string())?;
    if archive.len() > 4096 {
        return Err("Too many managed archive members".into());
    }
    let mut total = 0_u64;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let name = entry.name().map_err(|error| error.to_string())?;
        if name.contains('\\') || name.contains(':') || name.split('/').any(|part| part == "..") {
            return Err("Unsafe managed ZIP path".into());
        }
        let relative = entry.enclosed_name().ok_or("Unsafe managed ZIP path")?;
        if entry
            .unix_mode()
            .is_some_and(|mode| mode & 0o170000 == 0o120000)
        {
            return Err("Managed ZIP symlinks are not allowed".into());
        }
        total = total
            .checked_add(entry.size())
            .ok_or("Archive size overflow")?;
        if total > 4 * 1024 * 1024 * 1024 {
            return Err("Expanded managed archive exceeds limit".into());
        }
        let path = destination.join(relative);
        reject_archive_symlink_parents(destination, &path)?;
        if entry.is_dir() {
            fs::create_dir_all(&path).map_err(|e| e.to_string())?;
        } else {
            fs::create_dir_all(path.parent().ok_or("Missing archive parent")?)
                .map_err(|e| e.to_string())?;
            let mut file = fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| e.to_string())?;
            let declared_size = entry.size();
            let copied = std::io::copy(&mut (&mut entry).take(declared_size + 1), &mut file)
                .map_err(|e| e.to_string())?;
            if copied != declared_size {
                return Err("Managed ZIP member length mismatch".into());
            }
        }
    }
    Ok(())
}

fn safe_extract_targz(bytes: &[u8], destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination).map_err(|error| {
        format!(
            "could not create managed runtime directory `{}`: {error}",
            destination.display()
        )
    })?;
    let decoder = GzDecoder::new(bytes);
    let mut archive = Archive::new(decoder);
    let mut member_count = 0_u64;
    let mut expanded_bytes = 0_u64;
    for entry in archive
        .entries()
        .map_err(|error| format!("could not read managed runtime archive: {error}"))?
    {
        let mut entry = entry
            .map_err(|error| format!("could not read managed runtime archive entry: {error}"))?;
        let entry_path = entry
            .path()
            .map_err(|error| format!("could not read managed runtime archive path: {error}"))?;
        let entry_type = entry.header().entry_type();
        member_count += 1;
        expanded_bytes = expanded_bytes
            .checked_add(entry.size())
            .ok_or("Archive size overflow")?;
        if member_count > 4096 || expanded_bytes > 4 * 1024 * 1024 * 1024 {
            return Err("Expanded managed archive exceeds limit".into());
        }
        if entry_path.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        }) {
            return Err("managed runtime archive contains an unsafe path".to_string());
        }
        let output = destination.join(&entry_path);
        if !output.starts_with(destination) {
            return Err(
                "managed runtime archive attempted to write outside the runtime cache".to_string(),
            );
        }
        if entry_type.is_hard_link() {
            return Err("managed runtime archive contains an unsafe link entry".to_string());
        }
        if entry_type.is_symlink() {
            let target = entry
                .link_name()
                .map_err(|error| format!("could not read managed runtime symlink target: {error}"))?
                .ok_or_else(|| {
                    "managed runtime archive contains a symlink without a target".to_string()
                })?;
            ensure_safe_symlink_target(destination, &output, target.as_ref())?;
        } else if !entry_type.is_file() && !entry_type.is_dir() {
            return Err(
                "managed runtime archive contains a link or special file entry".to_string(),
            );
        }
        reject_archive_symlink_parents(destination, &output)?;
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(|error| {
                format!(
                    "could not create managed runtime extraction directory `{}`: {error}",
                    parent.display()
                )
            })?;
        }
        // No member may overwrite a previous file or follow a symlink directory.
        // Dependencies may share real directories, but never replace package files.
        if fs::symlink_metadata(&output).is_ok() {
            if entry_type.is_dir() && output.is_dir() {
                continue;
            }
            return Err("managed runtime archive contains duplicate paths".into());
        }
        entry
            .unpack(&output)
            .map_err(|error| format!("could not extract managed runtime archive: {error}"))?;
    }
    Ok(())
}

fn cleanup_stale_runtime_dir(path: &Path, label: &str) -> Result<(), String> {
    match fs::remove_dir_all(path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!(
            "could not clean stale managed runtime {label} directory `{}`: {error}",
            path.display()
        )),
    }
}

struct RuntimeStagingDirectory(PathBuf);

impl Drop for RuntimeStagingDirectory {
    fn drop(&mut self) {
        // This operation owns only its staging path; an activated build has moved.
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn normalized_join(base: &Path, relative: &Path) -> Option<PathBuf> {
    let mut output = base.to_path_buf();
    for component in relative.components() {
        match component {
            Component::CurDir => {}
            Component::Normal(value) => output.push(value),
            Component::ParentDir => {
                output.pop();
            }
            Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(output)
}

fn ensure_safe_symlink_target(
    destination: &Path,
    link_path: &Path,
    target: &Path,
) -> Result<(), String> {
    if target.is_absolute() {
        return Err("managed runtime archive contains an unsafe symlink target".to_string());
    }
    let parent = link_path.parent().unwrap_or(destination);
    let resolved = normalized_join(parent, target)
        .ok_or_else(|| "managed runtime archive contains an unsafe symlink target".to_string())?;
    if !resolved.starts_with(destination) {
        return Err("managed runtime archive contains an unsafe symlink target".to_string());
    }
    Ok(())
}

fn assert_symlinks_stay_under(root: &Path) -> Result<(), String> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(path) = stack.pop() {
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            format!(
                "could not inspect extracted managed runtime path `{}`: {error}",
                path.display()
            )
        })?;
        let file_type = metadata.file_type();
        if file_type.is_symlink() {
            let target = fs::read_link(&path).map_err(|error| {
                format!(
                    "could not inspect extracted managed runtime symlink `{}`: {error}",
                    path.display()
                )
            })?;
            ensure_safe_symlink_target(root, &path, &target)?;
        }
        if file_type.is_dir() {
            for entry in fs::read_dir(&path).map_err(|error| {
                format!(
                    "could not scan extracted managed runtime directory `{}`: {error}",
                    path.display()
                )
            })? {
                let entry = entry.map_err(|error| {
                    format!(
                        "could not scan extracted managed runtime directory `{}`: {error}",
                        path.display()
                    )
                })?;
                stack.push(entry.path());
            }
        }
    }
    Ok(())
}

fn find_runtime_binary(root: &Path, binary_name: &str) -> Result<Option<PathBuf>, String> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(path) = stack.pop() {
        let metadata = fs::metadata(&path).map_err(|error| {
            format!(
                "could not inspect extracted runtime path `{}`: {error}",
                path.display()
            )
        })?;
        if metadata.is_dir() {
            for entry in fs::read_dir(&path)
                .map_err(|error| format!("could not scan `{}`: {error}", path.display()))?
            {
                stack.push(
                    entry
                        .map_err(|error| format!("could not scan `{}`: {error}", path.display()))?
                        .path(),
                );
            }
        } else if path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| {
                name == binary_name || (cfg!(windows) && name == format!("{binary_name}.exe"))
            })
            .unwrap_or(false)
            && metadata.is_file()
        {
            return Ok(Some(path));
        }
    }
    Ok(None)
}

fn smoke_runtime_binary(path: &Path) -> Result<String, String> {
    let output = StdCommand::new(path)
        .arg("--version")
        .output()
        .map_err(|error| format!("could not run managed llama.cpp version smoke: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "managed llama.cpp version smoke failed with exit code {:?}: {}",
            output.status.code(),
            format!(
                "{}\n{}",
                String::from_utf8_lossy(&output.stderr),
                String::from_utf8_lossy(&output.stdout)
            )
            .trim()
            .chars()
            .take(4096)
            .collect::<String>()
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if !stdout.is_empty() {
        return Ok(stdout);
    }
    Ok(String::from_utf8_lossy(&output.stderr).trim().to_string())
}

fn check_glibc_version(required: &str, observed: &str) -> Result<(), String> {
    fn version(value: &str) -> Option<Vec<u32>> {
        value
            .split('.')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()
            .ok()
    }
    let minimum = version(required).ok_or("invalid managed runtime glibc requirement")?;
    let installed = version(observed).ok_or("could not determine the host glibc version")?;
    if installed < minimum {
        return Err(format!(
            "This llama.cpp package requires glibc {required}, but this machine has glibc {observed}. \
             The package is incompatible with this operating system; no runtime was downloaded. \
             An InferGrade runtime built for this system is required."
        ));
    }
    Ok(())
}

fn check_managed_runtime_host(entry: &Value) -> Result<(), String> {
    if cfg!(target_os = "linux") {
        if let Some(required) = entry
            .pointer("/platform/minimum_glibc")
            .and_then(Value::as_str)
        {
            let output = StdCommand::new("getconf")
                .arg("GNU_LIBC_VERSION")
                .output()
                .map_err(|error| {
                    format!("could not check runtime operating-system compatibility: {error}")
                })?;
            if !output.status.success() {
                return Err(
                    "could not determine the host glibc version before runtime installation".into(),
                );
            }
            let text = String::from_utf8_lossy(&output.stdout);
            let observed = text
                .split_whitespace()
                .last()
                .ok_or("missing host glibc version")?;
            check_glibc_version(required, observed)?;
        }
        let facts = host_compat::detect_host_facts();
        if let Some(reason) = host_compat::entry_host_incompatibility(entry, &facts) {
            return Err(format!(
                "This llama.cpp package {reason}. No runtime was downloaded."
            ));
        }
    }
    Ok(())
}

pub fn install_managed_llama_cpp_runtime(
    options: ManagedRuntimeInstallOptions,
) -> Result<Value, String> {
    let entry = managed_llama_cpp_runtime_entry(options.runtime_id.as_deref())?;
    if entry["platform"]["system"] != env::consts::OS
        || entry["platform"]["arch"] != env::consts::ARCH
    {
        return Err(
            "Selected runtime does not match this operating system and architecture".into(),
        );
    }
    install_managed_llama_cpp_runtime_from_manifest_entry(entry, options)
}

/// Install one already-verified catalog target after exact-build consent.
/// Raw receipt or target claims must never enter this path directly.
pub fn install_runtime_catalog_target(
    catalog: &RuntimeCatalog,
    target_name: &str,
    consent_runtime_build_id: &str,
    archive_bytes: Option<Vec<u8>>,
) -> Result<Value, String> {
    let target = catalog.install_target(
        target_name,
        env::consts::OS,
        env::consts::ARCH,
        consent_runtime_build_id,
    )?;
    let custom = target
        .get("custom")
        .and_then(Value::as_object)
        .ok_or_else(|| "runtime catalog target is missing custom metadata".to_string())?;
    let expected_length = target
        .get("length")
        .and_then(Value::as_u64)
        .ok_or_else(|| "runtime catalog target is missing length".to_string())?;
    let expected_archive_sha256 = target
        .get("sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| "runtime catalog target is missing sha256".to_string())?;
    if let Some(bytes) = archive_bytes.as_ref() {
        if bytes.len() as u64 != expected_length {
            return Err("runtime catalog target archive length mismatch".to_string());
        }
        if sha256_hex(bytes) != expected_archive_sha256 {
            return Err("runtime catalog target archive digest mismatch".to_string());
        }
    }
    let required = |key: &str| -> Result<&str, String> {
        custom
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("runtime catalog target is missing {key}"))
    };
    let runtime_id = required("runtime_id")?;
    let rollback_selection = ensure_rollback_selection(required("rollback_runtime_build_id")?)?;
    let entry = json!({
        "runtime_id": runtime_id,
        "version_label": custom.get("version_label").cloned().unwrap_or_else(|| json!(runtime_id)),
        "channel": required("maturity")?,
        "backend": "llama.cpp",
        "rollback_runtime_id": required("rollback_runtime_id")?,
        "upstream": custom.get("upstream").cloned().unwrap_or_else(|| json!({"project": "llama.cpp"})),
        "platform": {"system": required("system")?, "arch": required("arch")?},
        "provenance": custom.get("provenance").cloned().unwrap_or_else(|| json!("Runtime archive authenticated by the signed InferGrade catalog and exact SHA-256.")),
        "archive": {
            "url": required("archive_url")?,
            "sha256": expected_archive_sha256,
            "size_bytes": expected_length,
        },
        "expected_binaries": custom.get("expected_binaries").cloned().unwrap_or_else(|| json!(["llama-cli", "llama-server"])),
        "binary_names": custom.get("binary_names").cloned().unwrap_or_else(|| json!({
            "cli": "llama-cli", "server": "llama-server", "perplexity": "llama-perplexity"
        })),
        "download": {"requires_explicit_user_action": true},
        "catalog_assertion": {
            "spec_version": runtime_catalog::RUNTIME_CATALOG_SPEC_VERSION,
            "targets_version": catalog.versions.targets,
            "targets_sha256": catalog.targets_sha256,
            "target_name": target_name,
            "publisher": required("publisher")?,
        }
    });
    let result = install_managed_llama_cpp_runtime_from_manifest_entry(
        entry,
        ManagedRuntimeInstallOptions {
            runtime_id: Some(runtime_id.to_string()),
            archive_bytes,
        },
    )?;
    let validate_install = || -> Result<(), String> {
        let actual_build_id = result
            .pointer("/selection/runtime_build/runtime_build_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let expected_build_id = required("runtime_build_id")?;
        if actual_build_id != expected_build_id {
            return Err(format!(
                "runtime catalog build identity mismatch: expected {expected_build_id}, got {actual_build_id}"
            ));
        }
        let manifest_path = result
            .pointer("/selection/runtime_build/manifest_path")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                "installed runtime is missing its immutable build manifest".to_string()
            })?;
        let manifest: Value =
            serde_json::from_slice(&fs::read(manifest_path).map_err(|error| {
                format!("could not read installed runtime build manifest: {error}")
            })?)
            .map_err(|error| format!("installed runtime build manifest is invalid: {error}"))?;
        let files = manifest
            .pointer("/identity/files")
            .ok_or_else(|| "installed runtime build manifest is missing files".to_string())?;
        let actual_content_manifest = runtime_build_id_from_identity(files)?;
        let expected_content_manifest = required("build_manifest_files_sha256")?;
        if actual_content_manifest != expected_content_manifest {
            return Err(format!(
                "runtime catalog content manifest mismatch: expected {expected_content_manifest}, got {actual_content_manifest}"
            ));
        }
        Ok(())
    };
    if let Err(error) = validate_install() {
        write_selected_llama_cpp_runtime(&rollback_selection)?;
        return Err(error);
    }
    Ok(result)
}

fn runtime_selection_history_root() -> Result<PathBuf, String> {
    Ok(runtime_cache_root()?
        .join("llama.cpp")
        .join("selection-history"))
}

fn archive_runtime_selection(selection: &Value) -> Result<(), String> {
    let Some(build_id) = selection
        .pointer("/runtime_build/runtime_build_id")
        .and_then(Value::as_str)
    else {
        return Ok(());
    };
    let history_root = runtime_selection_history_root()?;
    fs::create_dir_all(&history_root)
        .map_err(|error| format!("could not create runtime selection history: {error}"))?;
    let path = history_root.join(format!("{build_id}.json"));
    if path.exists() {
        return Ok(());
    }
    let bytes = serde_json::to_vec_pretty(selection)
        .map_err(|error| format!("could not serialize runtime selection history: {error}"))?;
    let temporary = path.with_extension(format!("json.tmp-{}", std::process::id()));
    fs::write(&temporary, [bytes.as_slice(), b"\n"].concat())
        .map_err(|error| format!("could not write runtime selection history: {error}"))?;
    fs::rename(&temporary, &path)
        .map_err(|error| format!("could not activate runtime selection history: {error}"))
}

fn ensure_rollback_selection(runtime_build_id: &str) -> Result<Value, String> {
    let selected = load_selected_llama_cpp_runtime();
    if selected
        .pointer("/selection/runtime_build/runtime_build_id")
        .and_then(Value::as_str)
        == Some(runtime_build_id)
    {
        let selection = selected
            .get("selection")
            .cloned()
            .ok_or_else(|| "selected runtime record is incomplete".to_string())?;
        archive_runtime_selection(&selection)?;
        return Ok(selection);
    }
    let path = runtime_selection_history_root()?.join(format!("{runtime_build_id}.json"));
    let selection: Value = serde_json::from_slice(&fs::read(&path).map_err(|_| {
        format!("catalog runtime requires installed rollback build {runtime_build_id}")
    })?)
    .map_err(|error| format!("runtime rollback selection is invalid: {error}"))?;
    let root = managed_runtime_root_for_selection(&selection)?
        .ok_or_else(|| "runtime rollback selection is not a managed immutable build".to_string())?;
    if !root.is_dir() {
        return Err(format!(
            "runtime rollback build {runtime_build_id} is not installed"
        ));
    }
    Ok(selection)
}

/// Select an exact previously archived immutable build. Active run locks are
/// separate files and are never rewritten by this preference rollback.
pub fn rollback_selected_llama_cpp_runtime(runtime_build_id: &str) -> Result<Value, String> {
    let selection = ensure_rollback_selection(runtime_build_id)?;
    let path = write_selected_llama_cpp_runtime(&selection)?;
    Ok(json!({
        "status": "selected",
        "runtime_build_id": runtime_build_id,
        "path": path.display().to_string(),
        "message": "Selected runtime rolled back to the exact installed immutable build. Active run locks were not changed."
    }))
}

fn managed_runtime_root_for_selection(selection: &Value) -> Result<Option<PathBuf>, String> {
    if selection.get("source").and_then(Value::as_str) != Some("managed_download") {
        return Ok(None);
    }
    if let Some(runtime_build_id) = selection
        .pointer("/runtime_build/runtime_build_id")
        .and_then(Value::as_str)
    {
        return runtime_build_root(runtime_build_id).map(Some);
    }
    let runtime_id = selection
        .get("runtime_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "managed runtime selection is missing runtime identity".to_string())?;
    let runtime_id = safe_runtime_id(Some(runtime_id))?;
    managed_runtime_install_root(&runtime_id).map(Some)
}

pub fn remove_selected_llama_cpp_runtime(remove_managed_files: bool) -> Result<Value, String> {
    let selected_path = selected_llama_cpp_runtime_path()?;
    let selected_text = match fs::read_to_string(&selected_path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(format!(
                "could not read selected runtime `{}`: {error}",
                selected_path.display()
            ))
        }
    };
    let selection = selected_text
        .as_deref()
        .map(|text| {
            serde_json::from_str::<Value>(text)
                .map_err(|error| format!("could not parse selected runtime: {error}"))
        })
        .transpose()?;
    let managed_root = selection
        .as_ref()
        .and_then(|value| managed_runtime_root_for_selection(value).transpose())
        .transpose()?;
    let removed_selection = match fs::remove_file(&selected_path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(format!(
                "could not remove selected runtime `{}`: {error}",
                selected_path.display()
            ))
        }
    };
    // Runtime builds are immutable and may be referenced by resumable or crashed
    // attempts. Until a cross-process lease/recovery protocol exists, clearing a
    // preference never deletes managed bytes; safe pruning is a separate operation.
    let removed_managed_files = false;
    let retained_managed_files =
        remove_managed_files && managed_root.as_ref().is_some_and(|root| root.exists());
    let selected_source = selection
        .as_ref()
        .and_then(|value| value.get("source"))
        .and_then(Value::as_str)
        .unwrap_or("not_selected");
    Ok(json!({
        "status": if removed_selection || removed_managed_files { "removed" } else { "not_selected" },
        "removed_selection": removed_selection,
        "removed_managed_files": removed_managed_files,
        "retained_managed_files": retained_managed_files,
        "selected_runtime_path": selected_path.display().to_string(),
        "managed_runtime_root": managed_root.map(|path| path.display().to_string()),
        "selected_source": selected_source,
        "message": if removed_selection && retained_managed_files {
            "Selected llama.cpp runtime cleared. Immutable managed build bytes were retained for resumable runs; safe cache pruning is not available yet."
        } else if removed_selection {
            "Selected llama.cpp runtime cleared. Install the managed runtime again or select a runnable local binary before native first-run."
        } else {
            "No selected llama.cpp runtime was recorded. Install or select a runtime before native first-run."
        },
        "next_actions": [
            "install_managed_runtime",
            "select_existing_runtime"
        ],
    }))
}

pub fn install_managed_llama_cpp_runtime_from_manifest_entry(
    entry: Value,
    options: ManagedRuntimeInstallOptions,
) -> Result<Value, String> {
    verify_runtime_download_manifest(&entry)?;
    check_managed_runtime_host(&entry)?;
    let runtime_id = entry["runtime_id"]
        .as_str()
        .ok_or_else(|| "managed runtime id missing".to_string())?;
    if entry["download"]["requires_explicit_user_action"] != true {
        return Err("managed runtime install requires explicit user action".to_string());
    }
    let archive_url = runtime_archive_url(&entry)?;
    let expected_sha256 = runtime_archive_sha256(&entry)?;
    let bytes = match options.archive_bytes {
        Some(bytes) => bytes,
        None => fetch_runtime_archive(archive_url)?,
    };
    if let Some(expected_size) = entry.pointer("/archive/size_bytes").and_then(Value::as_u64) {
        if bytes.len() as u64 != expected_size {
            return Err(format!(
                "managed runtime archive length mismatch: expected {expected_size}, got {}",
                bytes.len()
            ));
        }
    }
    let actual_sha256 = sha256_hex(&bytes);
    if actual_sha256 != expected_sha256 {
        return Err(format!(
            "managed runtime checksum mismatch: expected {expected_sha256}, got {actual_sha256}"
        ));
    }

    let builds_root = runtime_builds_root()?;
    let staging_root = builds_root.join(format!(
        ".staging-{}-{}",
        safe_runtime_id(Some(runtime_id))?,
        std::process::id()
    ));
    cleanup_stale_runtime_dir(&staging_root, "staging")?;
    let _staging_cleanup = RuntimeStagingDirectory(staging_root.clone());
    safe_extract_runtime_archive(
        &bytes,
        &staging_root,
        entry["archive"]["format"].as_str().unwrap_or("tar.gz"),
    )?;
    for dependency in entry["dependencies"].as_array().into_iter().flatten() {
        let url = dependency["url"].as_str().ok_or("dependency URL missing")?;
        if !url.starts_with("https://github.com/ggml-org/llama.cpp/releases/download/") {
            return Err("dependency must be an official HTTPS release asset".into());
        }
        let data = fetch_runtime_archive(url)?;
        if dependency["size_bytes"].as_u64() != Some(data.len() as u64)
            || dependency["sha256"].as_str() != Some(sha256_hex(&data).as_str())
        {
            return Err("managed runtime dependency checksum or length mismatch".into());
        }
        safe_extract_runtime_archive(
            &data,
            &staging_root,
            dependency["format"].as_str().unwrap_or(""),
        )?;
    }
    assert_symlinks_stay_under(&staging_root)?;

    let cli_name = entry
        .pointer("/binary_names/cli")
        .and_then(Value::as_str)
        .unwrap_or("llama-cli");
    let server_name = entry
        .pointer("/binary_names/server")
        .and_then(Value::as_str)
        .unwrap_or("llama-server");
    let perplexity_name = entry
        .pointer("/binary_names/perplexity")
        .and_then(Value::as_str)
        .unwrap_or("llama-perplexity");
    let expected_binaries = entry["expected_binaries"]
        .as_array()
        .ok_or_else(|| "managed runtime manifest is missing expected_binaries".to_string())?;
    let cli = find_runtime_binary(&staging_root, cli_name)?
        .ok_or_else(|| "managed runtime archive did not contain llama-cli".to_string())?;
    // Official Linux CUDA companions use a separate top-level directory.
    // Keep the pinned archive tree in the receipt, and colocate loader libraries
    // with upstream executables so their $ORIGIN search path works after relocation.
    if entry["platform"]["system"] == "linux" && entry["accelerator"] == "cuda" {
        let binary_dir = cli
            .parent()
            .ok_or("managed runtime binary directory missing")?;
        for name in ["libcublas.so.12", "libcublasLt.so.12", "libcudart.so.12"] {
            let library = find_runtime_binary(&staging_root, name)?
                .ok_or_else(|| format!("managed CUDA companion is missing {name}"))?;
            let target = binary_dir.join(name);
            if library != target {
                let mut source = fs::File::open(&library).map_err(|e| e.to_string())?;
                let mut destination = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&target)
                    .map_err(|e| format!("could not colocate CUDA library: {e}"))?;
                std::io::copy(&mut source, &mut destination).map_err(|e| e.to_string())?;
            }
        }
    }
    let server = find_runtime_binary(&staging_root, server_name)?;
    let perplexity = find_runtime_binary(&staging_root, perplexity_name)?;
    let mut required_paths = Vec::new();
    for expected in expected_binaries {
        let Some(name) = expected.as_str() else {
            return Err("expected_binaries must contain only binary names".to_string());
        };
        let found = if name == cli_name {
            Some(cli.clone())
        } else if name == server_name {
            server.clone()
        } else if name == perplexity_name {
            perplexity.clone()
        } else {
            find_runtime_binary(&staging_root, name)?
        };
        let path = found.ok_or_else(|| {
            format!("managed runtime archive did not contain expected binary `{name}`")
        })?;
        required_paths.push(path);
    }
    set_executable_if_needed(&cli)?;
    if let Some(path) = server.as_ref() {
        set_executable_if_needed(path)?;
    }
    if let Some(path) = perplexity.as_ref() {
        set_executable_if_needed(path)?;
    }
    // Validate the complete protocol before changing the selected build.
    for path in &required_paths {
        set_executable_if_needed(path)?;
        smoke_runtime_binary(path).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    let version_output = smoke_runtime_binary(&cli)?;
    let server =
        server.ok_or_else(|| "managed runtime archive did not contain llama-server".to_string())?;
    let relative_cli = cli
        .strip_prefix(&staging_root)
        .map_err(|error| format!("could not resolve installed llama-cli path: {error}"))?
        .to_path_buf();
    let relative_server = server
        .strip_prefix(&staging_root)
        .map_err(|error| format!("could not resolve installed llama-server path: {error}"))?
        .to_path_buf();
    let relative_perplexity = perplexity
        .as_ref()
        .map(|path| {
            path.strip_prefix(&staging_root)
                .map(Path::to_path_buf)
                .map_err(|error| {
                    format!("could not resolve installed llama-perplexity path: {error}")
                })
        })
        .transpose()?;
    let mut role_paths = vec![("cli", cli.as_path()), ("server", server.as_path())];
    if let Some(path) = perplexity.as_ref() {
        role_paths.push(("perplexity", path.as_path()));
    }
    let (runtime_build_id, build_identity) = runtime_build_identity(&staging_root, &role_paths)?;
    let install_root = runtime_build_root(&runtime_build_id)?;
    fs::create_dir_all(&builds_root).map_err(|error| {
        format!(
            "could not create runtime build registry `{}`: {error}",
            builds_root.display()
        )
    })?;
    if install_root.exists() {
        let existing_cli = install_root.join(&relative_cli);
        let existing_server = install_root.join(&relative_server);
        let existing_perplexity = relative_perplexity
            .as_ref()
            .map(|relative| install_root.join(relative));
        let mut existing_roles = vec![
            ("cli", existing_cli.as_path()),
            ("server", existing_server.as_path()),
        ];
        if let Some(path) = existing_perplexity.as_ref() {
            existing_roles.push(("perplexity", path.as_path()));
        }
        let (existing_id, _) = runtime_build_identity(&install_root, &existing_roles)?;
        if existing_id != runtime_build_id {
            return Err(
                "content-addressed runtime registry contains a mismatched build".to_string(),
            );
        }
        fs::remove_dir_all(&staging_root).map_err(|error| {
            format!("could not clean duplicate runtime staging directory: {error}")
        })?;
    } else {
        fs::rename(&staging_root, &install_root)
            .map_err(|error| format!("could not activate immutable managed runtime: {error}"))?;
    }
    let installed_cli = install_root.join(&relative_cli);
    let installed_server = install_root.join(&relative_server);
    let installed_perplexity = relative_perplexity
        .as_ref()
        .map(|relative| install_root.join(relative));
    let file_count = build_identity
        .get("files")
        .and_then(Value::as_array)
        .map(Vec::len)
        .unwrap_or(0);
    let metadata_root = runtime_cache_root()?
        .join("llama.cpp")
        .join("build-metadata");
    fs::create_dir_all(&metadata_root)
        .map_err(|error| format!("could not create runtime build metadata directory: {error}"))?;
    let build_manifest_path = metadata_root.join(format!("{runtime_build_id}.json"));
    let build_manifest = json!({
        "registry_version": "infergrade_runtime_build_registry_v1",
        "runtime_build_id": runtime_build_id,
        "identity": build_identity,
    });
    let source_assertion = json!({
        "assertion_version": "infergrade_runtime_source_assertion_v1",
        "runtime_build_id": runtime_build_id,
        "runtime_id": runtime_id,
        "origin": "managed_download",
        "maturity": entry["channel"].clone(),
        "provenance": entry["provenance"].clone(),
        "archive": {
            "sha256": expected_sha256,
            "checksum_verified": true,
            "independent_signature_verified": false,
        },
        "accelerator": entry["accelerator"].clone(),
        "dependencies": entry.get("dependencies").cloned().unwrap_or_else(|| json!([])),
        "upstream": entry["upstream"].clone(),
        "catalog_assertion": entry.get("catalog_assertion").cloned().unwrap_or(Value::Null),
    });
    let build_manifest_bytes = serde_json::to_vec_pretty(&build_manifest)
        .map_err(|error| format!("could not serialize runtime build manifest: {error}"))?;
    if build_manifest_path.exists() {
        let existing = fs::read(&build_manifest_path)
            .map_err(|error| format!("could not read runtime build manifest: {error}"))?;
        let existing: Value = serde_json::from_slice(&existing)
            .map_err(|error| format!("runtime build manifest is invalid JSON: {error}"))?;
        if existing != build_manifest {
            return Err(
                "immutable runtime build manifest does not match the cached build".to_string(),
            );
        }
    } else {
        let temporary_manifest =
            build_manifest_path.with_extension(format!("json.tmp-{}", std::process::id()));
        {
            let mut file = fs::File::create(&temporary_manifest)
                .map_err(|error| format!("could not write runtime build manifest: {error}"))?;
            file.write_all(&build_manifest_bytes)
                .and_then(|_| file.write_all(b"\n"))
                .map_err(|error| format!("could not write runtime build manifest: {error}"))?;
        }
        fs::rename(&temporary_manifest, &build_manifest_path)
            .map_err(|error| format!("could not activate runtime build manifest: {error}"))?;
    }
    let source_assertion_id = runtime_build_id_from_identity(&source_assertion)?;
    let assertion_root = runtime_cache_root()?
        .join("llama.cpp")
        .join("source-assertions")
        .join(&runtime_build_id);
    fs::create_dir_all(&assertion_root)
        .map_err(|error| format!("could not create runtime source assertion registry: {error}"))?;
    let source_assertion_path = assertion_root.join(format!("{source_assertion_id}.json"));
    let source_assertion_bytes = serde_json::to_vec_pretty(&source_assertion)
        .map_err(|error| format!("could not serialize runtime source assertion: {error}"))?;
    if source_assertion_path.exists() {
        let existing = fs::read(&source_assertion_path)
            .map_err(|error| format!("could not read runtime source assertion: {error}"))?;
        let existing: Value = serde_json::from_slice(&existing)
            .map_err(|error| format!("runtime source assertion is invalid JSON: {error}"))?;
        if existing != source_assertion {
            return Err("immutable runtime source assertion does not match its id".to_string());
        }
    } else {
        let temporary_assertion =
            source_assertion_path.with_extension(format!("json.tmp-{}", std::process::id()));
        {
            let mut file = fs::File::create(&temporary_assertion)
                .map_err(|error| format!("could not write runtime source assertion: {error}"))?;
            file.write_all(&source_assertion_bytes)
                .and_then(|_| file.write_all(b"\n"))
                .map_err(|error| format!("could not write runtime source assertion: {error}"))?;
        }
        fs::rename(&temporary_assertion, &source_assertion_path)
            .map_err(|error| format!("could not activate runtime source assertion: {error}"))?;
    }
    let selection = json!({
        "runtime_id": runtime_id,
        "backend": "llama.cpp",
        "version_label": entry["version_label"].clone(),
        "accelerator": entry["accelerator"].clone(),
        "dependencies": entry["dependencies"].clone(),
        "source": "managed_download",
        "channel": entry["channel"].clone(),
        "provenance": entry["provenance"].clone(),
        "manifest_version": RUNTIME_MANIFEST_VERSION,
        "upstream": entry["upstream"].clone(),
        "archive": {
            "url": archive_url,
            "sha256": expected_sha256,
            "checksum_verified": true,
            "independent_signature_verified": false,
        },
        "catalog_assertion": entry.get("catalog_assertion").cloned().unwrap_or(Value::Null),
        "binaries": {
            "cli": installed_cli.display().to_string(),
            "server": installed_server.display().to_string(),
            "perplexity": installed_perplexity.map(|path| path.display().to_string()),
        },
        "runtime_build": {
            "runtime_build_id": runtime_build_id,
            "identity_version": "infergrade_runtime_build_v1",
            "content_scope": "managed_package",
            "file_count": file_count,
            "package_root": install_root.display().to_string(),
            "manifest_path": build_manifest_path.display().to_string(),
            "source_assertion_id": source_assertion_id,
            "source_assertion_path": source_assertion_path.display().to_string(),
        },
        "version_smoke": {
            "command": "--version",
            "output": version_output,
        },
        "selected_at_platform": {
            "system": env::consts::OS,
            "machine": env::consts::ARCH,
        },
    });
    let selected_path = write_selected_llama_cpp_runtime(&selection)?;

    Ok(json!({
        "status": "selected",
        "selection": selection,
        "path": selected_path.display().to_string(),
        "install_root": install_root.display().to_string(),
        "message": "Managed llama.cpp runtime installed as an immutable content-addressed build and selected. The archive checksum was verified; no independent signature was verified.",
    }))
}

fn write_selected_llama_cpp_runtime(selection: &Value) -> Result<PathBuf, String> {
    let selected_path = selected_llama_cpp_runtime_path()?;
    if let Ok(existing) = fs::read(&selected_path) {
        if let Ok(existing) = serde_json::from_slice::<Value>(&existing) {
            if let Some(existing_selection) = existing
                .get("selection")
                .or_else(|| (existing.get("runtime_id").is_some()).then_some(&existing))
            {
                archive_runtime_selection(existing_selection)?;
            }
        }
    }
    fs::create_dir_all(selected_path.parent().ok_or_else(|| {
        format!(
            "could not resolve selected runtime directory for `{}`",
            selected_path.display()
        )
    })?)
    .map_err(|error| format!("could not create selected runtime directory: {error}"))?;
    let body = serde_json::to_string_pretty(selection)
        .map_err(|error| format!("could not serialize selected runtime: {error}"))?;
    let temp_path = selected_path.with_extension(format!("json.tmp-{}", std::process::id()));
    fs::write(&temp_path, format!("{body}\n"))
        .map_err(|error| format!("could not write selected runtime: {error}"))?;
    fs::rename(&temp_path, &selected_path)
        .map_err(|error| format!("could not activate selected runtime: {error}"))?;
    Ok(selected_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};
    use tar::{Builder, Header};

    #[test]
    fn runtime_file_hashing_fits_windows_sized_thread_stacks() {
        let path = env::temp_dir().join(format!(
            "infergrade-small-stack-hash-{}",
            std::process::id()
        ));
        let bytes = vec![42_u8; 8192];
        fs::write(&path, &bytes).unwrap();
        let expected = sha256_hex(&bytes);
        let thread_path = path.clone();
        let digest = std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn(move || sha256_file(&thread_path))
            .unwrap()
            .join()
            .unwrap()
            .unwrap();
        assert_eq!(digest, expected);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn native_default_and_pins_cover_supported_desktop_platforms() {
        assert_eq!(preferred_execution_mode(), "local_native");
        for (system, arch, accelerator) in [
            ("windows", "x86_64", "cpu"),
            ("windows", "x86_64", "cuda"),
            ("linux", "x86_64", "cpu"),
            ("linux", "x86_64", "cuda"),
            ("linux", "x86_64", "vulkan"),
            ("windows", "x86_64", "vulkan"),
            ("linux", "aarch64", "cpu"),
            ("macos", "aarch64", "metal"),
        ] {
            let entry = recommended_runtime_for_platform(system, arch, accelerator);
            assert_eq!(
                entry["upstream"]["semantic_version"],
                bundled_native_releases()["release"]
            );
            assert!(verify_runtime_download_manifest(&entry).is_ok());
            assert!(entry["expected_binaries"]
                .as_array()
                .unwrap()
                .iter()
                .any(|name| name.as_str().unwrap().starts_with("llama-completion")));
        }
        assert_eq!(
            recommended_runtime_for_platform("windows", "aarch64", "cpu")
                ["supported_on_this_platform"],
            false
        );
    }

    #[test]
    fn recommendation_picks_the_first_build_the_host_can_load() {
        use host_compat::HostFacts;
        let ubuntu22 = HostFacts {
            glibc: Some("2.35".into()),
            glibcxx_minor: Some(30),
            vulkan_loader: Some(true),
        };
        let cpu = recommended_runtime_for_host("linux", "x86_64", "cpu", &ubuntu22);
        assert_eq!(cpu["runtime_id"], "llama-cpp-b13368-glibc228-x86_64-cpu");
        let vulkan = recommended_runtime_for_host("linux", "x86_64", "vulkan", &ubuntu22);
        assert_eq!(vulkan["runtime_id"], "llama-cpp-b13368-linux-x86_64-vulkan");
        assert!(verify_runtime_download_manifest(&vulkan).is_ok());

        // The same portable CPU build covers glibc 2.28 hosts.
        let rhel8 = HostFacts {
            glibc: Some("2.28".into()),
            glibcxx_minor: Some(25),
            vulkan_loader: Some(false),
        };
        let cpu = recommended_runtime_for_host("linux", "x86_64", "cpu", &rhel8);
        assert_eq!(cpu["runtime_id"], "llama-cpp-b13368-glibc228-x86_64-cpu");
        assert!(verify_runtime_download_manifest(&cpu).is_ok());

        // Older than any published build: refuse before download, no CPU hint for a CPU request.
        let centos7 = HostFacts {
            glibc: Some("2.17".into()),
            glibcxx_minor: Some(19),
            vulkan_loader: Some(false),
        };
        let cpu = recommended_runtime_for_host("linux", "x86_64", "cpu", &centos7);
        assert_eq!(cpu["supported_on_this_platform"], false);
        let message = cpu["message"].as_str().unwrap();
        assert!(message.contains("glibc 2.28"), "{message}");
        assert!(!message.contains("INFERGRADE_ACCELERATOR=cpu"), "{message}");
    }

    #[test]
    fn gpu_requests_report_reasons_instead_of_falling_back_to_cpu() {
        use host_compat::HostFacts;
        let ubuntu22 = HostFacts {
            glibc: Some("2.35".into()),
            glibcxx_minor: Some(30),
            vulkan_loader: Some(true),
        };
        // Every Linux NVIDIA host, old or new, gets the same portable CUDA build.
        for facts in [
            ubuntu22.clone(),
            HostFacts {
                glibc: Some("2.39".into()),
                glibcxx_minor: Some(33),
                vulkan_loader: None,
            },
        ] {
            let cuda = recommended_runtime_for_host("linux", "x86_64", "cuda", &facts);
            assert_eq!(cuda["runtime_id"], "llama-cpp-b13368-glibc228-x86_64-cuda");
            assert!(verify_runtime_download_manifest(&cuda).is_ok());
        }
        // Too old for every CUDA build: report reasons and the explicit CPU opt-in.
        let centos7 = HostFacts {
            glibc: Some("2.17".into()),
            glibcxx_minor: Some(19),
            vulkan_loader: Some(false),
        };
        let cuda = recommended_runtime_for_host("linux", "x86_64", "cuda", &centos7);
        assert_eq!(cuda["supported_on_this_platform"], false);
        assert_eq!(cuda["accelerator"], "cuda");
        let message = cuda["message"].as_str().unwrap();
        assert!(
            message.contains("glibc 2.28") && message.contains("glibc 2.38"),
            "{message}"
        );
        assert!(message.contains("INFERGRADE_ACCELERATOR=cpu"), "{message}");
        let no_loader = HostFacts {
            vulkan_loader: Some(false),
            ..ubuntu22
        };
        let vulkan = recommended_runtime_for_host("linux", "x86_64", "vulkan", &no_loader);
        assert_eq!(vulkan["supported_on_this_platform"], false);
        assert!(vulkan["message"]
            .as_str()
            .unwrap()
            .contains("libvulkan.so.1"));
        assert_eq!(
            vulkan["incompatible_builds"][0]["runtime_id"],
            "llama-cpp-b13368-linux-x86_64-vulkan"
        );
        let none =
            recommended_runtime_for_host("linux", "aarch64", "vulkan", &HostFacts::default());
        assert!(none["message"]
            .as_str()
            .unwrap()
            .contains("No managed vulkan llama.cpp build is published"));
    }

    #[test]
    fn every_linux_gpu_entry_declares_its_host_requirements() {
        for entry in managed_llama_cpp_runtime_manifest()["runtimes"]
            .as_array()
            .unwrap()
        {
            if entry["platform"]["system"] != "linux" || entry["accelerator"] == "cpu" {
                continue;
            }
            let id = entry["runtime_id"].as_str().unwrap_or("");
            assert!(
                entry.pointer("/platform/minimum_glibc").is_some(),
                "{id} must declare minimum_glibc"
            );
            if entry["accelerator"] == "vulkan" {
                assert_eq!(
                    entry.pointer("/platform/requires_vulkan_loader"),
                    Some(&json!(true)),
                    "{id}"
                );
            }
        }
    }

    #[test]
    fn managed_zip_extracts_files_and_rejects_traversal_and_collisions() {
        let root = env::temp_dir().join(format!("infergrade-zip-safety-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let make_zip = |name: &str| {
            let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
            writer
                .start_file(name, zip::write::SimpleFileOptions::default())
                .unwrap();
            writer.write_all(b"runtime").unwrap();
            writer.finish().unwrap().into_inner()
        };
        safe_extract_runtime_archive(&make_zip("bin/llama-cli.exe"), &root, "zip").unwrap();
        assert_eq!(
            fs::read(root.join("bin/llama-cli.exe")).unwrap(),
            b"runtime"
        );
        assert!(
            safe_extract_runtime_archive(&make_zip("bin/llama-cli.exe"), &root, "zip").is_err()
        );
        for name in ["../escape.exe", "C:/escape.exe", "bin\\escape.exe"] {
            assert!(safe_extract_runtime_archive(&make_zip(name), &root, "zip").is_err());
        }
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn managed_tar_rejects_duplicate_files_and_expanded_size_limit() {
        let root = env::temp_dir().join(format!("infergrade-tar-safety-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        append_tar_file(&mut builder, "bin/cli", b"first", 0o755);
        append_tar_file(&mut builder, "bin/cli", b"overwrite", 0o755);
        let bytes = builder.into_inner().unwrap().finish().unwrap();
        assert!(safe_extract_targz(&bytes, &root)
            .unwrap_err()
            .contains("duplicate"));
        assert_eq!(fs::read(root.join("bin/cli")).unwrap(), b"first");
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        let mut header = Header::new_gnu();
        header.set_size(4 * 1024 * 1024 * 1024 + 1);
        header.set_mode(0o755);
        header.set_cksum();
        builder
            .append_data(&mut header, "huge", std::io::empty())
            .unwrap();
        let bytes = builder.into_inner().unwrap().finish().unwrap();
        assert!(safe_extract_targz(&bytes, &root)
            .unwrap_err()
            .contains("limit"));
        assert!(!root.join("huge").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn standalone_windows_launcher_has_actionable_recovery() {
        let root = env::temp_dir().join(format!("infergrade-launcher-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let error =
            select_existing_llama_cpp_runtime(None, Some(root.join("llama.exe")), None, None)
                .unwrap_err();
        assert!(error.contains("managed runtime"));
        assert!(error.contains("llama-cli.exe"));
        let _ = fs::remove_dir_all(root);
    }

    fn env_test_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    #[cfg(unix)]
    #[test]
    fn runtime_build_identity_matches_shared_python_fixture() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/runtime_build_identity.json"
        ))
        .expect("runtime build identity fixture");
        let root = env::temp_dir().join(format!(
            "infergrade-runtime-shared-identity-fixture-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let mut owned_roles: Vec<(String, PathBuf)> = Vec::new();
        for item in fixture["tree"].as_array().expect("fixture tree") {
            let relative = item["relative_path"].as_str().expect("fixture path");
            let path = root.join(relative);
            fs::create_dir_all(path.parent().expect("fixture parent")).expect("fixture parent");
            fs::write(&path, item["content"].as_str().expect("fixture content"))
                .expect("fixture file");
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).expect("fixture mode");
            for role in item["roles"].as_array().expect("fixture roles") {
                owned_roles.push((
                    role.as_str().expect("fixture role").to_string(),
                    path.clone(),
                ));
            }
        }
        let roles: Vec<(&str, &Path)> = owned_roles
            .iter()
            .map(|(role, path)| (role.as_str(), path.as_path()))
            .collect();
        let (runtime_build_id, identity) = runtime_build_identity_for_platform(
            &root,
            &roles,
            fixture["identity"]["platform"]["system"]
                .as_str()
                .expect("fixture system"),
            fixture["identity"]["platform"]["arch"]
                .as_str()
                .expect("fixture arch"),
        )
        .expect("constructed runtime identity");
        assert_eq!(identity, fixture["identity"]);
        assert_eq!(runtime_build_id, fixture["runtime_build_id"]);
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn runtime_build_identity_rejects_directory_symlink() {
        use std::os::unix::fs::symlink;

        let root = env::temp_dir().join(format!(
            "infergrade-runtime-identity-directory-symlink-{}",
            std::process::id()
        ));
        let bin = root.join("bin");
        let libraries = root.join("libraries");
        fs::create_dir_all(&bin).expect("bin directory");
        fs::create_dir_all(&libraries).expect("libraries directory");
        let cli = bin.join("llama-cli");
        let server = bin.join("llama-server");
        fs::write(&cli, "cli").expect("cli");
        fs::write(&server, "server").expect("server");
        symlink(&libraries, root.join("library-alias")).expect("directory symlink");

        let error = runtime_build_identity(&root, &[("cli", &cli), ("server", &server)])
            .expect_err("directory symlink must be rejected");
        assert!(error.contains("directory symlink"));

        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn runtime_build_identity_excludes_role_assertions() {
        let root = env::temp_dir().join(format!(
            "infergrade-runtime-identity-role-assertions-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("runtime root");
        let cli = root.join("llama-cli");
        let server = root.join("llama-server");
        fs::write(&cli, "cli").expect("cli");
        fs::write(&server, "server").expect("server");

        let (first, _) = runtime_build_identity(
            &root,
            &[("cli", cli.as_path()), ("server", server.as_path())],
        )
        .expect("first identity");
        let (second, _) = runtime_build_identity(
            &root,
            &[("generation", cli.as_path()), ("service", server.as_path())],
        )
        .expect("second identity");

        assert_eq!(first, second);
        let _ = fs::remove_dir_all(root);
    }

    fn write_test_llama_binary(path: &Path, binary_label: &str) {
        #[cfg(windows)]
        {
            let _ = binary_label;
            static TEST_RUNTIME: OnceLock<PathBuf> = OnceLock::new();
            let source = TEST_RUNTIME.get_or_init(|| {
                let root = env::temp_dir().join(format!(
                    "infergrade-runner-engine-native-test-runtime-{}",
                    std::process::id()
                ));
                fs::create_dir_all(&root).expect("native test runtime directory");
                let source_path = root.join("runtime.rs");
                let executable_path = root.join("runtime.exe");
                fs::write(
                    &source_path,
                    "fn main() { println!(\"llama.cpp test runtime version 0.0-test\"); }\n",
                )
                .expect("native test runtime source");
                let status = StdCommand::new("rustc")
                    .arg(&source_path)
                    .arg("-o")
                    .arg(&executable_path)
                    .status()
                    .expect("run rustc for native test runtime");
                assert!(status.success(), "compile native test runtime");
                executable_path
            });
            fs::copy(source, path).expect("test llama executable");
        }
        #[cfg(not(windows))]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::write(
                path,
                format!("#!/bin/sh\necho '{binary_label} version 0.0-test'\n"),
            )
            .expect("test llama binary");
            let mut permissions = fs::metadata(path)
                .expect("test binary metadata")
                .permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(path, permissions).expect("test binary executable");
        }
    }

    fn test_runtime_binary_name(binary_label: &str) -> String {
        if cfg!(windows) {
            format!("{binary_label}.cmd")
        } else {
            binary_label.to_string()
        }
    }

    fn test_runtime_binary_body(binary_label: &str, marker: &str) -> Vec<u8> {
        if cfg!(windows) {
            format!("@echo off\r\necho {binary_label} version {marker}\r\n").into_bytes()
        } else {
            format!("#!/bin/sh\necho '{binary_label} version {marker}'\n").into_bytes()
        }
    }

    fn test_runtime_manifest_entry(archive_bytes: &[u8]) -> Value {
        let cli_name = test_runtime_binary_name("llama-cli");
        let server_name = test_runtime_binary_name("llama-server");
        let perplexity_name = test_runtime_binary_name("llama-perplexity");
        json!({
            "runtime_id": "llama-cpp-managed-test",
            "channel": "infergrade_stable",
            "backend": "llama.cpp",
            "version_label": "llama.cpp managed test",
            "upstream": {
                "project": "ggml-org/llama.cpp",
                "tag": "test"
            },
            "platform": {
                "system": env::consts::OS,
                "arch": env::consts::ARCH
            },
            "archive": {
                "url": "https://downloads.infergrade.test/llama-cpp-managed-test.tar.gz",
                "sha256": sha256_hex(archive_bytes),
                "signature_url": Value::Null
            },
            "download": {
                "requires_explicit_user_action": true
            },
            "expected_binaries": [&cli_name, &server_name, &perplexity_name],
            "binary_names": {
                "cli": &cli_name,
                "server": &server_name,
                "perplexity": &perplexity_name
            },
            "rollback_runtime_id": LLAMA_CPP_RUNTIME_ID,
            "provenance": "Test archive with checksum verification only.",
        })
    }

    fn test_runtime_candidate_entry() -> Value {
        let mut entry = test_runtime_manifest_entry(b"candidate-archive");
        entry["channel"] = json!("reviewed_candidate");
        entry["archive"]["format"] = json!("tar.gz");
        entry["archive"]["size_bytes"] = json!(17);
        entry
    }

    #[test]
    fn runtime_candidate_materialization_accepts_exact_isolated_request() {
        let cache = env::temp_dir().join(format!(
            "infergrade-runtime-candidate-valid-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&cache);
        let entry = test_runtime_candidate_entry();
        let consent = entry["archive"]["sha256"].as_str().expect("sha256");

        validate_runtime_candidate_materialization(&entry, consent, &cache)
            .expect("exact candidate request");
    }

    #[test]
    fn runtime_candidate_materialization_rejects_stable_or_catalog_claims() {
        let cache = env::temp_dir().join(format!(
            "infergrade-runtime-candidate-policy-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&cache);
        let mut entry = test_runtime_candidate_entry();
        let consent = entry["archive"]["sha256"]
            .as_str()
            .expect("sha256")
            .to_string();

        entry["channel"] = json!("infergrade_stable");
        let error = validate_runtime_candidate_materialization(&entry, &consent, &cache)
            .expect_err("stable channel must fail");
        assert!(error.contains("reviewed_candidate or upstream_release"));

        entry["channel"] = json!("reviewed_candidate");
        entry["catalog_assertion"] = json!({"target_name": "unverified"});
        let error = validate_runtime_candidate_materialization(&entry, &consent, &cache)
            .expect_err("catalog assertion must fail");
        assert!(error.contains("cannot authenticate catalog_assertion"));
    }

    #[test]
    fn runtime_candidate_materialization_rejects_wrong_platform_or_consent() {
        let cache = env::temp_dir().join(format!(
            "infergrade-runtime-candidate-identity-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&cache);
        let mut entry = test_runtime_candidate_entry();
        let consent = entry["archive"]["sha256"]
            .as_str()
            .expect("sha256")
            .to_string();

        entry["platform"]["system"] = json!("different-os");
        let error = validate_runtime_candidate_materialization(&entry, &consent, &cache)
            .expect_err("wrong platform must fail");
        assert!(error.contains("does not match this host"));

        entry["platform"]["system"] = json!(env::consts::OS);
        let wrong_consent = "0".repeat(64);
        let error = validate_runtime_candidate_materialization(&entry, &wrong_consent, &cache)
            .expect_err("wrong consent must fail");
        assert!(error.contains("archive consent mismatch"));
    }

    #[test]
    fn runtime_candidate_materialization_rejects_unbounded_or_nonempty_cache() {
        let cache = env::temp_dir().join(format!(
            "infergrade-runtime-candidate-cache-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&cache);
        let mut entry = test_runtime_candidate_entry();
        let consent = entry["archive"]["sha256"]
            .as_str()
            .expect("sha256")
            .to_string();

        entry["archive"]["size_bytes"] = json!(RUNTIME_CANDIDATE_MAX_ARCHIVE_BYTES + 1);
        let error = validate_runtime_candidate_materialization(&entry, &consent, &cache)
            .expect_err("oversized archive must fail");
        assert!(error.contains("archive size must be between"));

        entry["archive"]["size_bytes"] = json!(17);
        fs::create_dir_all(&cache).expect("candidate cache");
        fs::write(cache.join("selected_runtime.json"), "existing").expect("existing cache");
        let error = validate_runtime_candidate_materialization(&entry, &consent, &cache)
            .expect_err("nonempty cache must fail");
        assert!(error.contains("must be empty"));
        let _ = fs::remove_dir_all(cache);
    }

    #[cfg(unix)]
    #[test]
    fn runtime_candidate_materialization_rejects_symlinked_cache() {
        use std::os::unix::fs::symlink;

        let root = env::temp_dir().join(format!(
            "infergrade-runtime-candidate-symlink-{}",
            std::process::id()
        ));
        let cache = root.join("cache-link");
        let target = root.join("target");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&target).expect("cache target");
        symlink(&target, &cache).expect("cache symlink");
        let entry = test_runtime_candidate_entry();
        let consent = entry["archive"]["sha256"].as_str().expect("sha256");

        let error = validate_runtime_candidate_materialization(&entry, consent, &cache)
            .expect_err("symlinked cache must fail");
        assert!(error.contains("must not be a symlink"));
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn managed_runtime_glibc_floor_rejects_ubuntu22_upstream_archive() {
        let error = check_glibc_version("2.38", "2.35").expect_err("Ubuntu22 is incompatible");
        assert!(error.contains("no runtime was downloaded"));
        assert!(check_glibc_version("2.35", "2.35").is_ok());
        assert!(check_glibc_version("2.38", "2.39").is_ok());
        assert!(check_glibc_version("2.38", "unknown").is_err());
    }

    #[test]
    #[cfg(unix)]
    fn managed_smoke_failure_preserves_loader_diagnostics() {
        let path = env::temp_dir().join(format!("infergrade-smoke-error-{}", std::process::id()));
        fs::write(
            &path,
            "#!/bin/sh\necho 'GLIBC_2.38 not found' >&2\nexit 1\n",
        )
        .unwrap();
        set_executable_if_needed(&path).unwrap();
        let error = smoke_runtime_binary(&path).expect_err("failed version smoke");
        assert!(
            error.contains("GLIBC_2.38 not found"),
            "synthetic loader smoke error: {error}"
        );
        let _ = fs::remove_file(path);
    }

    #[test]
    #[cfg(unix)]
    fn failed_server_smoke_preserves_selected_runtime() {
        let _guard = env_test_lock().lock().unwrap();
        let cache = env::temp_dir().join(format!(
            "infergrade-server-smoke-failure-{}",
            std::process::id()
        ));
        let previous = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &cache);
        fs::create_dir_all(cache.join("llama.cpp")).unwrap();
        let selection_path = selected_llama_cpp_runtime_path().unwrap();
        fs::write(
            &selection_path,
            "{\"runtime_id\":\"previous-working-build\"}",
        )
        .unwrap();
        let mut builder = Builder::new(GzEncoder::new(Vec::new(), Compression::default()));
        for name in ["llama-cli", "llama-server", "llama-perplexity"] {
            let body = if name == "llama-server" {
                b"#!/bin/sh\necho 'server library missing' >&2\nexit 1\n".to_vec()
            } else {
                test_runtime_binary_body(name, "working")
            };
            append_tar_file(&mut builder, &format!("bin/{name}"), &body, 0o755);
        }
        let archive = builder.into_inner().unwrap().finish().unwrap();
        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            test_runtime_manifest_entry(&archive),
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("bad server");
        assert!(error.contains("server library missing"));
        assert!(!runtime_builds_root()
            .unwrap()
            .read_dir()
            .unwrap()
            .any(|entry| {
                entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".staging-")
            }));
        assert_eq!(
            fs::read_to_string(&selection_path).unwrap(),
            "{\"runtime_id\":\"previous-working-build\"}"
        );
        match previous {
            Some(value) => env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", value),
            None => env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR"),
        }
        let _ = fs::remove_dir_all(cache);
    }

    fn append_tar_file(
        builder: &mut Builder<GzEncoder<Vec<u8>>>,
        path: &str,
        body: &[u8],
        mode: u32,
    ) {
        let mut header = Header::new_gnu();
        header.set_size(body.len() as u64);
        header.set_mode(mode);
        header.set_cksum();
        builder
            .append_data(&mut header, path, body)
            .expect("append test archive file");
    }

    fn test_runtime_archive_with_marker(marker: &str) -> Vec<u8> {
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        let cli_name = test_runtime_binary_name("llama-cli");
        let server_name = test_runtime_binary_name("llama-server");
        let perplexity_name = test_runtime_binary_name("llama-perplexity");
        let cli = test_runtime_binary_body("llama-cli", marker);
        let server = test_runtime_binary_body("llama-server", marker);
        let perplexity = test_runtime_binary_body("llama-perplexity", marker);
        append_tar_file(
            &mut builder,
            &format!("llama-test/bin/{cli_name}"),
            &cli,
            0o755,
        );
        append_tar_file(
            &mut builder,
            &format!("llama-test/bin/{server_name}"),
            &server,
            0o755,
        );
        append_tar_file(
            &mut builder,
            &format!("llama-test/bin/{perplexity_name}"),
            &perplexity,
            0o755,
        );
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip")
    }

    fn test_runtime_archive() -> Vec<u8> {
        test_runtime_archive_with_marker("managed-test")
    }

    fn test_runtime_archive_without_perplexity() -> Vec<u8> {
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        let cli_name = test_runtime_binary_name("llama-cli");
        let server_name = test_runtime_binary_name("llama-server");
        append_tar_file(
            &mut builder,
            &format!("llama-test/bin/{cli_name}"),
            &test_runtime_binary_body("llama-cli", "managed-test"),
            0o755,
        );
        append_tar_file(
            &mut builder,
            &format!("llama-test/bin/{server_name}"),
            &test_runtime_binary_body("llama-server", "managed-test"),
            0o755,
        );
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip")
    }

    fn symlink_runtime_archive() -> Vec<u8> {
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        let mut header = Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        header.set_cksum();
        builder
            .append_link(
                &mut header,
                "llama-test/bin/llama-cli",
                "/tmp/outside-llama-cli",
            )
            .expect("append symlink");
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip")
    }

    #[cfg(unix)]
    fn internal_symlink_runtime_archive() -> Vec<u8> {
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut builder = Builder::new(encoder);
        append_tar_file(
            &mut builder,
            "llama-test/bin/llama-cli-real",
            b"#!/bin/sh\necho 'llama-cli version managed-test'\n",
            0o755,
        );
        let mut header = Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_size(0);
        header.set_mode(0o777);
        header.set_cksum();
        builder
            .append_link(&mut header, "llama-test/bin/llama-cli", "llama-cli-real")
            .expect("append internal symlink");
        append_tar_file(
            &mut builder,
            "llama-test/bin/llama-server",
            b"#!/bin/sh\necho 'llama-server version managed-test'\n",
            0o755,
        );
        append_tar_file(
            &mut builder,
            "llama-test/bin/llama-perplexity",
            b"#!/bin/sh\necho 'llama-perplexity version managed-test'\n",
            0o755,
        );
        let encoder = builder.into_inner().expect("finish tar");
        encoder.finish().expect("finish gzip")
    }

    fn unsafe_runtime_archive() -> Vec<u8> {
        fn write_octal(field: &mut [u8], value: u64) {
            for byte in field.iter_mut() {
                *byte = b'0';
            }
            let text = format!("{value:o}");
            let start = field.len().saturating_sub(text.len() + 1);
            field[start..start + text.len()].copy_from_slice(text.as_bytes());
            field[field.len() - 1] = 0;
        }

        let body = b"escape";
        let mut tar_bytes = Vec::new();
        let mut header = [0u8; 512];
        header[..16].copy_from_slice(b"../outside-cache");
        write_octal(&mut header[100..108], 0o644);
        write_octal(&mut header[108..116], 0);
        write_octal(&mut header[116..124], 0);
        write_octal(&mut header[124..136], body.len() as u64);
        write_octal(&mut header[136..148], 0);
        for byte in &mut header[148..156] {
            *byte = b' ';
        }
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        let checksum: u32 = header.iter().map(|byte| u32::from(*byte)).sum();
        let checksum_text = format!("{checksum:06o}\0 ");
        header[148..156].copy_from_slice(checksum_text.as_bytes());
        tar_bytes.extend_from_slice(&header);
        tar_bytes.extend_from_slice(body);
        let padding = (512 - (body.len() % 512)) % 512;
        tar_bytes.extend(std::iter::repeat_n(0, padding));
        tar_bytes.extend([0u8; 1024]);

        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&tar_bytes).expect("write unsafe tar");
        encoder.finish().expect("finish gzip")
    }

    #[test]
    fn normalizes_hosted_and_local_api_urls() {
        assert_eq!(
            normalize_api_url("").expect("hosted default"),
            "https://api.infergrade.com/"
        );
        assert_eq!(
            normalize_api_url("api.infergrade.com").expect("hosted shorthand"),
            "https://api.infergrade.com/"
        );
        assert_eq!(
            normalize_api_url("localhost:8000").expect("local shorthand"),
            "http://localhost:8000/"
        );
        assert_eq!(
            normalize_api_url("127.0.0.1:8000").expect("loopback shorthand"),
            "http://127.0.0.1:8000/"
        );
        assert_eq!(
            normalize_api_url("[::1]:8000").expect("IPv6 loopback shorthand"),
            "http://[::1]:8000/"
        );
    }

    #[test]
    fn rejects_cleartext_hosted_api_urls() {
        let error =
            normalize_api_url("http://api.infergrade.com").expect_err("cleartext hosted rejected");
        assert!(error.contains("HTTPS"));
    }

    #[test]
    fn desktop_pairing_payload_prefers_native_on_apple_silicon() {
        let environment = desktop_environment();
        assert_eq!(environment["source"], "desktop_rust_supervisor");
        if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            assert_eq!(preferred_execution_mode(), "local_native");
            assert_eq!(environment["hardware_class"], "apple_silicon");
        }
    }

    #[test]
    fn extracts_pairing_error_details_from_hub_envelopes() {
        assert_eq!(
            pairing_error_detail(&json!({"error": {"message": "pair code expired"}})),
            Some("pair code expired")
        );
        assert_eq!(
            pairing_error_detail(&json!({"detail": "pair_code is required"})),
            Some("pair_code is required")
        );
    }

    #[test]
    fn runtime_download_manifest_requires_supply_chain_and_rollback_fields() {
        let valid = json!({
            "runtime_id": "llama-cpp-metal-2026-05",
            "channel": "infergrade_stable",
            "backend": "llama.cpp",
            "upstream": {"tag": "b0000"},
            "platform": {"system": "macos", "arch": "aarch64"},
            "archive": {
                "url": "https://downloads.infergrade.com/runtimes/llama-cpp-metal-2026-05.tar.zst",
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "signature_url": "https://downloads.infergrade.com/runtimes/llama-cpp-metal-2026-05.tar.zst.minisig",
            },
            "expected_binaries": ["llama-cli", "llama-server", "llama-perplexity"],
            "rollback_runtime_id": "llama-cpp-homebrew-stable-2026-04",
        });
        assert!(verify_runtime_download_manifest(&valid).is_ok());

        let mut windows = valid.clone();
        windows["platform"] = json!({"system": "windows", "arch": "x86_64"});
        windows["expected_binaries"] = json!(["llama-cli.exe", "llama-server.exe"]);
        windows["binary_names"] = json!({
            "cli": "llama-cli.exe",
            "server": "llama-server.exe"
        });
        assert!(verify_runtime_download_manifest(&windows).is_ok());

        let mut insecure = valid.clone();
        insecure["archive"]["url"] =
            Value::String("http://example.com/runtime.tar.zst".to_string());
        assert!(verify_runtime_download_manifest(&insecure)
            .expect_err("insecure runtime url rejected")
            .contains("HTTPS"));

        let mut missing_checksum = valid.clone();
        missing_checksum["archive"]["sha256"] = Value::String("abc".to_string());
        assert!(verify_runtime_download_manifest(&missing_checksum)
            .expect_err("short checksum rejected")
            .contains("sha256"));

        let mut missing_rollback = valid;
        missing_rollback["rollback_runtime_id"] = Value::String(String::new());
        assert!(verify_runtime_download_manifest(&missing_rollback)
            .expect_err("rollback required")
            .contains("rollback"));
    }

    #[test]
    fn managed_runtime_manifest_lists_checksum_verified_macos_metal_lane_with_explicit_download() {
        let manifest = managed_llama_cpp_runtime_manifest();
        assert_eq!(manifest["runtime_family"], "llama.cpp");
        assert_eq!(manifest["manifest_version"], RUNTIME_MANIFEST_VERSION);
        assert_eq!(manifest["channels"]["runtime_family"], "llama.cpp");
        let runtimes = manifest["runtimes"].as_array().expect("runtime entries");
        let default_tag = manifest["default_release"].as_str().expect("default tag");
        let current = runtimes
            .iter()
            .find(|entry| {
                entry["platform"]["system"] == "macos"
                    && entry["accelerator"] == "metal"
                    && entry["upstream"]["tag"] == default_tag
            })
            .expect("current macOS Metal entry");
        assert_eq!(
            current["archive"]["url"],
            format!("https://github.com/ggml-org/llama.cpp/releases/download/{default_tag}/llama-{default_tag}-bin-macos-arm64.tar.gz")
        );
        assert_eq!(current["expected_binaries"][0], "llama-cli");
        assert_eq!(current["verification"]["independent_signature"], false);
        // Every build a fresh install can get has an older, installable rollback.
        for entry in runtimes {
            assert!(
                verify_runtime_download_manifest(entry).is_ok(),
                "{}",
                entry["runtime_id"]
            );
            assert_eq!(entry["download"]["requires_explicit_user_action"], true);
            // A pin over the download cap passes every other check, then fails on install.
            for archive in std::iter::once(&entry["archive"])
                .chain(entry["dependencies"].as_array().into_iter().flatten())
            {
                let size = archive["size_bytes"].as_u64().expect("pinned size");
                assert!(
                    (1..=MAX_MANAGED_RUNTIME_ARCHIVE_BYTES).contains(&size),
                    "{}: {size} bytes",
                    entry["runtime_id"]
                );
            }
            let rollback = runtimes
                .iter()
                .find(|other| other["runtime_id"] == entry["rollback_runtime_id"])
                .expect("rollback entry");
            assert_eq!(rollback["channel"], "previous_release");
            if entry["channel"] != "previous_release" {
                assert!(
                    build_number(rollback["upstream"]["tag"].as_str())
                        < build_number(entry["upstream"]["tag"].as_str()),
                    "{}",
                    entry["runtime_id"]
                );
            }
        }
        // Upstream stopped building Intel Macs; they stay on its last release.
        let intel = recommended_runtime_for_platform("macos", "x86_64", "cpu");
        assert_eq!(intel["runtime_id"], "llama-cpp-b12977-macos-x86_64-cpu");
        assert_eq!(
            verified_runtime_download_policy()["manifest_verifier"],
            "ready"
        );
        if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            assert_eq!(
                recommended_llama_cpp_runtime()["runtime_id"],
                "llama-cpp-b13368-macos-aarch64-metal"
            );
        }
    }

    #[test]
    fn runtime_update_is_announced_only_for_older_managed_builds() {
        let current = |accelerator: &str| {
            json!({
                "runtime_id": format!("new-{accelerator}"),
                "version_label": "llama.cpp v1.2.0",
                "upstream": {"tag": "b13368"},
            })
        };
        let selected = |source: &str, upstream: Value| {
            json!({"status": "selected", "selection": {
                "runtime_id": "old", "version_label": "llama.cpp b9050", "accelerator": "cuda",
                "source": source, "upstream": upstream,
            }})
        };
        let status = |value: &Value| llama_cpp_runtime_update(value, current)["status"].clone();
        // The offer stays on the selection's accelerator, and the command names that build.
        let old = llama_cpp_runtime_update(
            &selected("managed_download", json!({"tag": "b9050"})),
            current,
        );
        assert_eq!(old["status"], "available");
        assert_eq!(old["selected_runtime_id"], "old");
        assert_eq!(old["recommended_runtime_id"], "new-cuda");
        assert_eq!(
            old["command"],
            "infergrade-runner runtime install --runtime-id new-cuda"
        );
        let message = old["message"].as_str().unwrap();
        assert!(
            message.contains("v1.2.0") && message.contains("b9050"),
            "{message}"
        );
        // Signed-catalog selections record the build as `release`.
        let catalog = selected("managed_download", json!({"release": "b10069"}));
        assert_eq!(status(&catalog), "available");
        for (tag, expected) in [
            ("b13368", "current"),
            ("b14000", "current"),
            ("local", "unknown"),
            // A forked build's number is not comparable with upstream's.
            ("prism-b9596", "unknown"),
        ] {
            let value = selected("managed_download", json!({ "tag": tag }));
            assert_eq!(status(&value), expected, "{tag}");
        }
        // A machine no current build can run on must not be told to install one.
        let none = |_: &str| json!({"runtime_id": "llama-cpp-native-manual"});
        assert_eq!(
            llama_cpp_runtime_update(&catalog, none)["status"],
            "unknown"
        );
        // The user's own binary is never called old.
        let own = selected("selected_existing", json!({"tag": "b9050"}));
        assert_eq!(status(&own), "not_applicable");
        let nothing = json!({"status": "not_selected", "selection": Value::Null});
        assert_eq!(status(&nothing), "not_applicable");
    }

    #[test]
    fn selections_without_a_recorded_accelerator_use_their_manifest_entry_or_apple_metal() {
        let accelerator = |value: Value| managed_selection_accelerator(&value);
        let legacy = json!({"runtime_id": "llama-cpp-b11429-windows-x86_64-cuda"});
        assert_eq!(accelerator(legacy).as_deref(), Some("cuda"));
        let catalog = |system: &str, machine: &str| {
            json!({
                "runtime_id": "llama-cpp-b10069-macos-arm64-metal",
                "accelerator": Value::Null,
                "selected_at_platform": {"system": system, "machine": machine},
            })
        };
        assert_eq!(
            accelerator(catalog("macos", "aarch64")).as_deref(),
            Some("metal")
        );
        // Guessing here could offer a GPU user a CPU build.
        assert_eq!(accelerator(catalog("linux", "x86_64")), None);
    }

    #[test]
    fn signed_catalog_rollbacks_stay_installable() {
        let catalog: Value =
            serde_json::from_str(include_str!("../../../runtime/catalog/catalog-source.json"))
                .expect("catalog source");
        let targets: Vec<_> = catalog["targets"].as_object().unwrap().values().collect();
        for target in &targets {
            let rollback = &target["custom"]["rollback_runtime_id"];
            let managed = managed_llama_cpp_runtime_manifest()["runtimes"]
                .as_array()
                .unwrap()
                .iter()
                .any(|entry| entry["runtime_id"] == *rollback);
            let in_catalog = targets
                .iter()
                .any(|other| other["custom"]["runtime_id"] == *rollback);
            assert!(managed || in_catalog, "{rollback} cannot be installed");
        }
    }

    #[test]
    fn managed_runtime_channels_describe_manual_update_policy() {
        let channels = managed_llama_cpp_runtime_channels();
        assert_eq!(channels["runtime_family"], "llama.cpp");
        let entries = channels["channels"].as_array().expect("channel entries");
        let stable = entries
            .iter()
            .find(|entry| entry["channel"] == "infergrade_stable")
            .expect("stable channel");
        assert_eq!(stable["default"], false);
        assert_eq!(stable["managed_by_infergrade"], true);
        assert_eq!(stable["install_policy"], "explicit_only");
        assert_eq!(stable["update_policy"], "manual_only");

        let local = entries
            .iter()
            .find(|entry| entry["channel"] == "local_binary")
            .expect("local binary channel");
        assert_eq!(local["managed_by_infergrade"], false);
        assert_eq!(local["update_policy"], "not_managed");
        assert!(local["provenance_expectation"]
            .as_str()
            .unwrap_or("")
            .contains("User-selected"));
    }

    #[test]
    fn managed_runtime_install_verifies_checksum_extracts_and_selects_runtime() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-install-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive();
        let entry = test_runtime_manifest_entry(&archive);

        let result = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect("managed runtime install");

        assert_eq!(result["status"], "selected");
        assert_eq!(result["selection"]["source"], "managed_download");
        assert_eq!(result["selection"]["archive"]["checksum_verified"], true);
        assert_eq!(
            result["selection"]["archive"]["independent_signature_verified"],
            false
        );
        let cli = result["selection"]["binaries"]["cli"]
            .as_str()
            .expect("selected cli path");
        assert!(Path::new(cli).is_file());
        assert!(result["selection"]["version_smoke"]["output"]
            .as_str()
            .unwrap_or("")
            .contains("managed-test"));
        let manifest_path = result["selection"]["runtime_build"]["manifest_path"]
            .as_str()
            .expect("registry manifest path");
        let registry: Value =
            serde_json::from_slice(&fs::read(manifest_path).expect("registry manifest"))
                .expect("registry manifest JSON");
        assert_eq!(
            registry["registry_version"],
            "infergrade_runtime_build_registry_v1"
        );
        let assertion_path = result["selection"]["runtime_build"]["source_assertion_path"]
            .as_str()
            .expect("source assertion path");
        let assertion: Value =
            serde_json::from_slice(&fs::read(assertion_path).expect("source assertion"))
                .expect("source assertion JSON");
        assert_eq!(
            assertion["assertion_version"],
            "infergrade_runtime_source_assertion_v1"
        );
        assert_eq!(assertion["origin"], "managed_download");
        assert_eq!(assertion["archive"]["checksum_verified"], true);
        assert_eq!(
            assertion["archive"]["sha256"],
            result["selection"]["archive"]["sha256"]
        );
        assert_eq!(
            runtime_build_id_from_identity(&assertion).expect("source assertion id"),
            result["selection"]["runtime_build"]["source_assertion_id"]
        );

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_keeps_distinct_builds_side_by_side() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-side-by-side-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive_a = test_runtime_archive_with_marker("build-a");
        let archive_b = test_runtime_archive_with_marker("build-b");

        let first = install_managed_llama_cpp_runtime_from_manifest_entry(
            test_runtime_manifest_entry(&archive_a),
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive_a),
            },
        )
        .expect("first immutable runtime build");
        let second = install_managed_llama_cpp_runtime_from_manifest_entry(
            test_runtime_manifest_entry(&archive_b),
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive_b),
            },
        )
        .expect("second immutable runtime build");

        let first_id = first["selection"]["runtime_build"]["runtime_build_id"]
            .as_str()
            .expect("first build id");
        let second_id = second["selection"]["runtime_build"]["runtime_build_id"]
            .as_str()
            .expect("second build id");
        assert_ne!(first_id, second_id);
        assert!(runtime_build_root(first_id).expect("first root").is_dir());
        assert!(runtime_build_root(second_id).expect("second root").is_dir());
        assert!(first["selection"]["binaries"]["cli"]
            .as_str()
            .unwrap_or("")
            .contains(first_id));
        assert!(second["selection"]["binaries"]["cli"]
            .as_str()
            .unwrap_or("")
            .contains(second_id));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn identical_runtime_bytes_accept_distinct_source_assertions() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-source-assertions-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive();
        let first_entry = test_runtime_manifest_entry(&archive);
        let mut promoted_entry = test_runtime_manifest_entry(&archive);
        promoted_entry["runtime_id"] = json!("llama-cpp-managed-test-promoted");
        promoted_entry["channel"] = json!("reviewed_candidate");
        promoted_entry["provenance"] =
            json!("Same bytes, separately reviewed promotion assertion.");

        let first = install_managed_llama_cpp_runtime_from_manifest_entry(
            first_entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive.clone()),
            },
        )
        .expect("first source assertion");
        let promoted = install_managed_llama_cpp_runtime_from_manifest_entry(
            promoted_entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect("second source assertion for identical bytes");

        assert_eq!(
            first["selection"]["runtime_build"]["runtime_build_id"],
            promoted["selection"]["runtime_build"]["runtime_build_id"]
        );
        assert_ne!(
            first["selection"]["runtime_build"]["source_assertion_id"],
            promoted["selection"]["runtime_build"]["source_assertion_id"]
        );

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_clear_retains_immutable_build_even_with_active_lock() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-active-lock-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let runtime_build_id = "a".repeat(64);
        let build_root = runtime_build_root(&runtime_build_id).expect("build root");
        fs::create_dir_all(&build_root).expect("build root");
        let selected_path = selected_llama_cpp_runtime_path().expect("selected path");
        fs::create_dir_all(selected_path.parent().expect("selected parent"))
            .expect("selected parent");
        fs::write(
            &selected_path,
            serde_json::to_vec(&json!({
                "runtime_id": "managed-active-test",
                "source": "managed_download",
                "runtime_build": {"runtime_build_id": runtime_build_id},
                "binaries": {"cli": build_root.join("llama-cli")}
            }))
            .expect("selection json"),
        )
        .expect("selection");
        let locks_root = runtime_cache_dir.join("llama.cpp").join("locks");
        fs::create_dir_all(&locks_root).expect("locks root");
        fs::write(
            locks_root.join("lock.json"),
            serde_json::to_vec(&json!({
                "runtime_lock_id": "lock-active",
                "runtime_build_id": runtime_build_id,
                "status": "active"
            }))
            .expect("lock json"),
        )
        .expect("active lock");

        let removed = remove_selected_llama_cpp_runtime(true).expect("selection cleared safely");
        assert_eq!(removed["removed_selection"], true);
        assert_eq!(removed["removed_managed_files"], false);
        assert_eq!(removed["retained_managed_files"], true);
        assert!(!selected_path.is_file());
        assert!(build_root.is_dir());

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_rejects_checksum_mismatch_before_extracting() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-checksum-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive();
        let mut entry = test_runtime_manifest_entry(&archive);
        entry["archive"]["sha256"] = Value::String(
            "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
        );

        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("checksum mismatch rejected");

        assert!(error.contains("checksum mismatch"));
        assert!(!runtime_cache_dir.join("llama.cpp").join("managed").exists());

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_rejects_path_traversal_archive() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-traversal-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = unsafe_runtime_archive();
        let entry = test_runtime_manifest_entry(&archive);

        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("path traversal rejected");

        assert!(error.contains("unsafe path") || error.contains("outside the runtime cache"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_rejects_link_entries() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-link-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = symlink_runtime_archive();
        let entry = test_runtime_manifest_entry(&archive);

        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("link entry rejected");

        assert!(
            error.contains("link entry")
                || error.contains("unsafe symlink target")
                || error.contains("link or special file")
        );

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[cfg(unix)]
    #[test]
    fn managed_runtime_install_allows_internal_symlink_entries() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-internal-link-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = internal_symlink_runtime_archive();
        let entry = test_runtime_manifest_entry(&archive);

        let result = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect("internal symlink archive accepted");

        assert_eq!(result["selection"]["archive"]["checksum_verified"], true);
        assert!(result["selection"]["binaries"]["cli"]
            .as_str()
            .unwrap_or("")
            .ends_with("llama-cli"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_requires_declared_expected_binaries() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-missing-binary-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive_without_perplexity();
        let entry = test_runtime_manifest_entry(&archive);

        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("missing expected binary rejected");

        assert!(error.contains("llama-perplexity"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_accepts_optional_perplexity_binary() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-optional-perplexity-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive_without_perplexity();
        let mut entry = test_runtime_manifest_entry(&archive);
        entry["expected_binaries"] = json!([
            test_runtime_binary_name("llama-cli"),
            test_runtime_binary_name("llama-server")
        ]);

        let result = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect("optional perplexity binary may be absent");

        assert!(result["selection"]["binaries"]["perplexity"].is_null());
        assert_eq!(
            result["selection"]["runtime_build"]["content_scope"],
            "managed_package"
        );

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn managed_runtime_install_preserves_legacy_root_when_selection_write_fails() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-managed-rollback-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let archive = test_runtime_archive();
        let entry = test_runtime_manifest_entry(&archive);
        let install_root =
            managed_runtime_install_root("llama-cpp-managed-test").expect("install root");
        fs::create_dir_all(&install_root).expect("existing install root");
        fs::write(install_root.join("old-runtime-marker"), "old").expect("old marker");
        let selected_path = selected_llama_cpp_runtime_path().expect("selected path");
        fs::create_dir_all(&selected_path).expect("directory blocks selection file");

        let error = install_managed_llama_cpp_runtime_from_manifest_entry(
            entry,
            ManagedRuntimeInstallOptions {
                runtime_id: None,
                archive_bytes: Some(archive),
            },
        )
        .expect_err("selection write failure rejected");

        assert!(error.contains("selected runtime"));
        assert!(install_root.join("old-runtime-marker").is_file());

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn runtime_status_reports_stale_selected_runtime_without_treating_it_as_available() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-stale-runtime-cache-{}",
            std::process::id()
        ));
        let missing_runtime = runtime_cache_dir.join("missing-llama-cli");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let selected_path = selected_llama_cpp_runtime_path().expect("selected path");
        fs::create_dir_all(selected_path.parent().expect("selected parent"))
            .expect("runtime cache dir");
        fs::write(
            &selected_path,
            serde_json::to_string_pretty(&json!({
                "runtime_id": "llama-cpp-stale-test",
                "source": "selected_existing",
                "binaries": {"cli": missing_runtime.display().to_string()}
            }))
            .expect("selection json"),
        )
        .expect("selected runtime");

        let status = llama_cpp_runtime_status();

        assert_eq!(status["selected_runtime"]["status"], "stale");
        assert_eq!(status["native_runtime_status"], "missing");
        assert_eq!(status["selected_channel"]["channel"], "local_binary");
        assert!(status["recovery"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("Select a valid runtime"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn runtime_status_does_not_call_unselected_runtime_local_binary() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-unselected-runtime-cache-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let status = llama_cpp_runtime_status();

        assert_eq!(status["selected_runtime"]["status"], "not_selected");
        assert_eq!(status["selected_channel"]["channel"], "not_selected");
        assert_eq!(
            status["selected_channel"]["update_policy"],
            "not_applicable"
        );
        assert_ne!(status["selected_channel"]["channel"], "local_binary");

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn support_redacts_private_fields_and_entire_headers() {
        assert_eq!(
            redact_support_text("HTTP Set-Cookie  : session=FIXTURE_PRIVATE"),
            "[redacted]"
        );
        assert_eq!(
            redact_support_text("Authorization \t: Basic FIXTURE_PRIVATE"),
            "[redacted]"
        );
        let result = redact_support_value(json!({
            "Cookie": "session=FIXTURE_PRIVATE",
            "Set-Cookie": "session=FIXTURE_PRIVATE",
            "raw_outputs": ["FIXTURE_PRIVATE"],
            "prompt": "FIXTURE_PRIVATE",
            "message": "HTTP Cookie: session=FIXTURE_PRIVATE; other=FIXTURE_PRIVATE",
            "error": "Authorization: Basic FIXTURE_PRIVATE",
            "download": "fetch https://example.test/file?X-Amz-Signature=FIXTURE_PRIVATE",
            "pairingCode": "FIXTURE_PRIVATE",
            "rawOutputs": ["FIXTURE_PRIVATE"],
            "messages": [{"content": "FIXTURE_PRIVATE"}],
            "authorization_present": "FIXTURE_PRIVATE",
            "unexpected": "FIXTURE_PRIVATE",
            "prompt_tokens": 42,
            "progress": "loading"
        }));
        assert_eq!(result["progress"], "loading");
        assert_eq!(result["prompt_tokens"], 42);
        assert!(!result.to_string().contains("FIXTURE_PRIVATE"));
    }

    #[test]
    fn support_summary_preserves_recovery_hints_without_secrets() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-support-cache-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);
        let first_run = json!({
            "result": {
                "status": "completed",
                "evidence_kind": "native_first_run"
            },
            "artifact": {
                "path": "/tmp/qbhr_path_secret/native-first-run-result.json"
            },
            "bundle_artifact": {
                "path": "/tmp/infergrade/IGRP-8421-bundle.json"
            },
            "upload": {
                "uploaded": false,
                "reason": "Bearer qbhr_reason_secret",
                "run_id": "qbhr_run_secret",
                "bundle_id": "igrp_bundle_secret",
                "server": {
                    "authorization": "Bearer qbhr_secret_token",
                    "echo": "qbhr_secret_token"
                }
            }
        });

        let summary = build_support_summary(
            Some("0.2.4-test"),
            json!({
                "profile": {"status": "present"},
                "token": {"status": "present"},
                "access_token": "qbhr_secret_token"
            }),
            Some(first_run),
            &[
                "Authorization: Bearer qbhr_secret_token".to_string(),
                "pairing failed for code IGRP-8421".to_string(),
                "PRIVATE MODEL TRAFFIC".to_string(),
            ],
        );

        assert_eq!(
            summary["export_kind"],
            "infergrade_runner_support_summary_v1"
        );
        assert_eq!(summary["secrets_excluded"], true);
        assert_eq!(summary["app_version"], "0.2.4-test");
        assert_eq!(
            summary["runtime"]["selected_channel"]["channel"],
            "not_selected"
        );
        assert_eq!(summary["pairing"]["access_token"], "[redacted]");
        assert_eq!(
            summary["first_run"]["upload_status"],
            "not_uploaded_or_failed"
        );
        assert_eq!(
            summary["first_run"]["upload_reason"],
            "[redacted] [redacted]"
        );
        assert_eq!(summary["first_run"]["run_id"], "[redacted]");
        assert_eq!(summary["first_run"]["bundle_id"], "[redacted]");
        assert!(!summary["first_run"]["artifact_path"]
            .as_str()
            .expect("artifact path")
            .contains("qbhr_path_secret"));
        assert!(!summary["first_run"]["bundle_artifact_path"]
            .as_str()
            .expect("bundle artifact path")
            .contains("IGRP-8421"));
        assert!(summary["next_actions"]
            .as_array()
            .expect("next actions")
            .iter()
            .any(|action| action["action"] == "retry_upload"));
        let rendered = serde_json::to_string(&summary).expect("summary JSON");
        assert!(!rendered.contains("qbhr_secret_token"));
        assert!(!rendered.contains("PRIVATE MODEL TRAFFIC"));
        assert!(!rendered.contains("qbhr_reason_secret"));
        assert!(!rendered.contains("qbhr_run_secret"));
        assert!(!rendered.contains("igrp_bundle_secret"));
        assert!(!rendered.contains("qbhr_path_secret"));
        assert!(!rendered.contains("IGRP-8421"));
        assert!(!rendered.contains("Bearer qbhr"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn runtime_plan_is_inspection_only_and_recommends_platform_lane() {
        let plan =
            llama_cpp_runtime_plan(json!({"status": "not_selected", "selection": Value::Null}));
        assert_eq!(plan["runtime_family"], "llama.cpp");
        assert_eq!(
            plan["download_policy"]["requires_explicit_user_action"],
            true
        );
        assert!(
            plan["message"]
                .as_str()
                .unwrap_or("")
                .contains("install command")
                || plan["native_runtime_status"] == "available"
        );
        if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
            assert_eq!(
                plan["recommended_runtime"]["runtime_id"],
                "llama-cpp-b13368-macos-aarch64-metal"
            );
            assert_eq!(plan["recommended_runtime"]["accelerator"], "metal");
        }
    }

    #[test]
    fn selects_existing_llama_cpp_runtime_from_explicit_path_without_installing() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-runtime-cache-{}",
            std::process::id()
        ));
        let runtime_path = env::temp_dir().join(format!(
            "infergrade-runner-engine-llama-cli-{}{}",
            std::process::id(),
            if cfg!(windows) { ".exe" } else { "" }
        ));
        write_test_llama_binary(&runtime_path, "llama-cli");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let selection = select_existing_llama_cpp_runtime(
            Some("llama-cpp-selected-test"),
            Some(runtime_path.clone()),
            None,
            None,
        )
        .expect("runtime selection");

        assert_eq!(selection["status"], "selected");
        assert_eq!(
            selection["selection"]["runtime_id"],
            "llama-cpp-selected-test"
        );
        assert_eq!(selection["selection"]["source"], "selected_existing");
        assert_eq!(selection["selection"]["channel"], "local_binary");
        assert!(selection["message"]
            .as_str()
            .unwrap_or("")
            .contains("No download or install command was run"));
        let selected = load_selected_llama_cpp_runtime();
        assert_eq!(selected["status"], "selected");
        assert_eq!(
            selected["selection"]["binaries"]["cli"],
            fs::canonicalize(&runtime_path)
                .expect("canonical runtime path")
                .display()
                .to_string()
        );
        let plan = llama_cpp_runtime_plan(selected);
        assert_eq!(plan["native_runtime_status"], "available");
        let status = llama_cpp_runtime_status();
        assert_eq!(status["selected_channel"]["channel"], "local_binary");
        assert_eq!(status["selected_channel"]["update_policy"], "not_managed");
        assert_eq!(status["update_policy"]["automatic_updates"], false);

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_file(runtime_path);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn unlabeled_existing_runtime_uses_cli_fingerprint_identity() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-derived-runtime-cache-{}",
            std::process::id()
        ));
        let runtime_path = env::temp_dir().join(format!(
            "infergrade-runner-engine-derived-llama-cli-{}{}",
            std::process::id(),
            if cfg!(windows) { ".exe" } else { "" }
        ));
        write_test_llama_binary(&runtime_path, "llama-cli");
        let expected_sha256 = sha256_file(&runtime_path).expect("runtime fingerprint");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let selection =
            select_existing_llama_cpp_runtime(None, Some(runtime_path.clone()), None, None)
                .expect("runtime selection");

        assert_eq!(
            selection["selection"]["runtime_id"],
            format!("llama-cpp-local-{expected_sha256}")
        );
        assert_eq!(
            selection["selection"]["runtime_identity_basis"],
            "cli_sha256"
        );
        assert!(selection["selection"]["version_label"]
            .as_str()
            .unwrap_or("")
            .contains("0.0-test"));
        assert_ne!(selection["selection"]["runtime_id"], LLAMA_CPP_RUNTIME_ID);

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_file(runtime_path);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn selects_windows_cuda_preview_runtime_with_complete_binary_set() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-cuda-cache-{}",
            std::process::id()
        ));
        let runtime_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-cuda-runtime-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&runtime_dir);
        fs::create_dir_all(&runtime_dir).expect("runtime dir");
        let cli_path = runtime_dir.join("llama-cli.exe");
        let server_path = runtime_dir.join("llama-server.exe");
        let perplexity_path = runtime_dir.join("llama-perplexity.exe");
        write_test_llama_binary(&cli_path, "llama-cli");
        write_test_llama_binary(&server_path, "llama-server");
        write_test_llama_binary(&perplexity_path, "llama-perplexity");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let selection = select_existing_llama_cpp_runtime(
            Some(WINDOWS_CUDA_PREVIEW_RUNTIME_ID),
            Some(cli_path.clone()),
            None,
            None,
        )
        .expect("windows cuda preview runtime selected");

        assert_eq!(
            selection["selection"]["runtime_id"],
            WINDOWS_CUDA_PREVIEW_RUNTIME_ID
        );
        assert_eq!(
            selection["selection"]["binary_set"],
            WINDOWS_CUDA_BINARY_SET
        );
        assert_eq!(selection["selection"]["support_tier"], "preview");
        assert_eq!(selection["selection"]["checksum_verified"], false);
        assert!(selection["selection"]["claim_boundary"]
            .as_str()
            .unwrap_or("")
            .contains("full Hub loop"));
        assert_eq!(
            selection["selection"]["binaries"]["server"],
            fs::canonicalize(&server_path)
                .expect("canonical server path")
                .display()
                .to_string()
        );
        assert_eq!(
            load_selected_llama_cpp_runtime()["selection"]["binaries"]["perplexity"],
            fs::canonicalize(&perplexity_path)
                .expect("canonical perplexity path")
                .display()
                .to_string()
        );

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_dir);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn windows_cuda_preview_runtime_rejects_partial_binary_set() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-cuda-partial-cache-{}",
            std::process::id()
        ));
        let runtime_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-cuda-partial-runtime-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&runtime_dir);
        fs::create_dir_all(&runtime_dir).expect("runtime dir");
        let cli_path = runtime_dir.join("llama-cli.exe");
        let server_path = runtime_dir.join("llama-server.exe");
        write_test_llama_binary(&cli_path, "llama-cli");
        write_test_llama_binary(&server_path, "llama-server");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let error = select_existing_llama_cpp_runtime(
            Some(WINDOWS_CUDA_PREVIEW_RUNTIME_ID),
            Some(cli_path),
            None,
            None,
        )
        .expect_err("partial windows cuda runtime rejected");

        assert!(error.contains("perplexity"));
        assert_eq!(load_selected_llama_cpp_runtime()["status"], "not_selected");

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_dir);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn selected_runtime_rejects_non_executable_or_non_llama_files() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-invalid-runtime-cache-{}",
            std::process::id()
        ));
        let invalid_path = runtime_cache_dir.join("llama-cli");
        fs::create_dir_all(&runtime_cache_dir).expect("runtime cache dir");
        fs::write(&invalid_path, b"not a runnable llama.cpp binary").expect("invalid file");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let error = select_existing_llama_cpp_runtime(
            Some("llama-cpp-invalid-test"),
            Some(invalid_path),
            None,
            None,
        )
        .expect_err("invalid runtime rejected");

        assert!(
            error.contains("executable")
                || error.contains("execute")
                || error.contains("llama.cpp")
        );
        assert_eq!(load_selected_llama_cpp_runtime()["status"], "not_selected");

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn selected_runtime_rejects_unsafe_runtime_ids() {
        let error = select_existing_llama_cpp_runtime(
            Some("../bad"),
            Some(PathBuf::from("/definitely/missing/llama-cli")),
            None,
            None,
        )
        .expect_err("unsafe runtime id rejected");
        assert!(error.contains("runtime_id"));
    }

    #[test]
    fn clears_selected_runtime_without_deleting_runtime_bytes() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-runner-engine-remove-runtime-cache-{}",
            std::process::id()
        ));
        let local_binary = env::temp_dir().join(format!(
            "infergrade-runner-engine-local-binary-{}",
            std::process::id()
        ));
        fs::create_dir_all(&runtime_cache_dir).expect("runtime cache dir");
        fs::write(&local_binary, b"local llama-cli").expect("local runtime binary");
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let local_selection = json!({
            "runtime_id": "llama-cpp-local-test",
            "source": "selected_existing",
            "channel": "local_binary",
            "binaries": {
                "cli": local_binary.display().to_string(),
            },
        });
        write_selected_llama_cpp_runtime(&local_selection).expect("selected local runtime");
        let removed = remove_selected_llama_cpp_runtime(true).expect("local selection removed");
        assert_eq!(removed["removed_selection"], true);
        assert_eq!(removed["removed_managed_files"], false);
        assert!(local_binary.exists());
        assert_eq!(load_selected_llama_cpp_runtime()["status"], "not_selected");

        let managed_root = managed_runtime_install_root("llama-cpp-b13368-macos-aarch64-metal")
            .expect("managed root");
        fs::create_dir_all(&managed_root).expect("managed runtime root");
        fs::write(managed_root.join("llama-cli"), b"managed llama-cli")
            .expect("managed runtime binary");
        let managed_selection = json!({
            "runtime_id": "llama-cpp-b13368-macos-aarch64-metal",
            "source": "managed_download",
            "channel": "infergrade_stable",
            "binaries": {
                "cli": managed_root.join("llama-cli").display().to_string(),
            },
        });
        write_selected_llama_cpp_runtime(&managed_selection).expect("selected managed runtime");
        let removed = remove_selected_llama_cpp_runtime(true).expect("managed runtime removed");
        assert_eq!(removed["removed_selection"], true);
        assert_eq!(removed["removed_managed_files"], false);
        assert_eq!(removed["retained_managed_files"], true);
        assert!(managed_root.exists());
        assert!(removed["message"]
            .as_str()
            .expect("message")
            .contains("safe cache pruning is not available yet"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_file(local_binary);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn pairing_status_reads_profile_without_exposing_token() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "access_token": "qbhr_secret",
            "runner_id": "runner_123",
            "label": "Test runner",
            "preferred_execution_mode": "local_native",
        });
        let sanitized = sanitized_runner_profile(&profile);
        assert_eq!(sanitized["runner_id"], "runner_123");
        assert_eq!(sanitized["has_access_token"], true);
        assert_eq!(sanitized.get("access_token"), None);
    }

    #[test]
    fn pairing_response_does_not_return_runner_token_to_ui() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "access_token": "qbhr_secret",
            "runner_id": "runner_123",
            "label": "Test runner",
        });
        let response = ui_pairing_response(
            json!({
                "runner_profile": profile.clone(),
                "other": "unchanged",
            }),
            &profile,
            PathBuf::from("/tmp/infergrade/runner_profile.json"),
        );

        assert_eq!(response["runner_profile"]["runner_id"], "runner_123");
        assert_eq!(response["runner_profile"]["has_access_token"], true);
        assert_eq!(response["other"], "unchanged");
        assert!(!response.to_string().contains("qbhr_secret"));
        assert_eq!(response["runner_profile"].get("access_token"), None);
    }

    #[test]
    fn listener_start_plan_prefers_os_token_without_exposing_secret() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "access_token": "qbhr_secret",
            "runner_id": "runner_123",
            "preferred_execution_mode": "local_native",
        });
        let plan = build_listener_start_plan("api.infergrade.com", false, Some(&profile), true)
            .expect("listener plan");

        assert_eq!(plan["api_url"], "https://api.infergrade.com/");
        assert_eq!(plan["runner_id"], "runner_123");
        assert_eq!(plan["execution_mode"], "local_native");
        assert_eq!(plan["credential_source"], "saved_pairing");
        assert_eq!(plan["can_start"], true);
        assert!(!plan.to_string().contains("qbhr_secret"));
    }

    #[test]
    fn listener_start_plan_rejects_stale_profile_without_os_token() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "access_token": "qbhr_secret",
            "runner_id": "runner_123",
        });
        let stale = build_listener_start_plan("api.infergrade.com", false, Some(&profile), false)
            .expect("listener plan");
        assert_eq!(stale["credential_source"], "missing");
        assert_eq!(stale["can_start"], false);
        assert_eq!(stale["profile_token_status"], "present");
        assert_eq!(stale["token_status"], "missing");

        let typed = build_listener_start_plan("api.infergrade.com", true, None, false)
            .expect("typed token plan");
        assert_eq!(typed["credential_source"], "typed_input");
        assert_eq!(typed["can_start"], true);
    }

    #[test]
    fn listener_start_plan_allows_profile_without_embedded_token_when_os_token_exists() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "runner_id": "runner_123",
        });
        let plan = build_listener_start_plan("api.infergrade.com", false, Some(&profile), true)
            .expect("listener plan");
        assert_eq!(plan["credential_source"], "saved_pairing");
        assert_eq!(plan["profile_token_status"], "missing");
        assert_eq!(plan["token_status"], "present");
        assert_eq!(plan["can_start"], true);
    }

    #[test]
    fn listener_start_plan_will_not_send_saved_token_to_different_api_origin() {
        let profile = json!({
            "api_url": "https://api.infergrade.com/",
            "runner_id": "runner_123",
        });
        let plan = build_listener_start_plan("http://127.0.0.1:8000", false, Some(&profile), true)
            .expect("listener plan");
        assert_eq!(plan["api_url"], "http://127.0.0.1:8000/");
        assert_eq!(plan["credential_source"], "api_mismatch");
        assert_eq!(plan["profile_api_url_status"], "mismatch");
        assert_eq!(plan["can_start"], false);

        let typed = build_listener_start_plan("http://127.0.0.1:8000", true, Some(&profile), true)
            .expect("typed token plan");
        assert_eq!(typed["credential_source"], "typed_input");
        assert_eq!(typed["can_start"], true);
    }

    #[test]
    fn listener_start_plan_uses_the_same_rule_as_every_request() {
        let can_start = |profile: Value, asked: &str| {
            build_listener_start_plan(asked, false, Some(&profile), true).expect("listener plan")
                ["can_start"]
                == true
        };
        let paired = || json!({"api_url": "https://api.infergrade.com", "runner_id": "runner_123"});
        assert!(can_start(paired(), "https://API.infergrade.com.:443/base"));
        assert!(!can_start(paired(), "https://user@api.infergrade.com"));
        assert!(!can_start(paired(), "https://api.infergrade.com\\path"));
        assert!(!can_start(
            json!({"runner_id": "runner_123"}),
            "https://api.infergrade.com"
        ));
    }

    #[test]
    fn listener_output_redacts_child_env_token_before_browser_event() {
        let redacted = redact_listener_text(
            "starting with qbhr_secret_token in stderr",
            &[String::from("qbhr_secret_token")],
        );

        assert_eq!(redacted, "starting with [redacted] in stderr");
        assert!(!redacted.contains("qbhr_secret_token"));
        assert_eq!(
            redact_listener_text("login hf_test_private_credential, done", &[]),
            "login [redacted], done"
        );
        assert_eq!(
            redact_listener_text("Unicode ✓ hf_first_token hf_second_token", &[]),
            "Unicode ✓ [redacted] [redacted]"
        );
    }

    #[test]
    fn rust_worker_protocol_payloads_match_python_bridge_contract_shape() {
        let register =
            runner_register_payload("runner_123", "local_native", Some("host-a".to_string()));
        assert_eq!(register["runner_id"], "runner_123");
        assert_eq!(register["execution_modes"][0], "local_native");
        assert_eq!(register["status"], "starting");
        assert_eq!(register["runner_kind"], "local_listener");
        assert_eq!(register["capabilities"]["run_token_supported"], true);
        assert_eq!(register["capabilities"]["auto_upload"], true);
        assert_eq!(register["capabilities"]["observed_runtime_v1"], true);
        assert_eq!(register["environment"]["source"], "desktop_rust_supervisor");

        let heartbeat = runner_heartbeat_payload(
            "listening",
            None,
            Some("host-a".to_string()),
            Some("Runner is listening for jobs."),
        );
        assert_eq!(heartbeat["status"], "listening");
        assert_eq!(
            heartbeat["metadata"]["message"],
            "Runner is listening for jobs."
        );
        assert_eq!(heartbeat["current_run_id"], Value::Null);

        let claim = claim_run_job_payload(
            "runner_123",
            "local_native",
            Some("run_1"),
            None,
            Some("host-a".to_string()),
        );
        assert_eq!(claim["worker_id"], "runner_123");
        assert_eq!(claim["execution_mode"], "local_native");
        assert_eq!(claim["run_id"], "run_1");
        assert_eq!(claim["provider_id"], Value::Null);

        let combined = json!({
            "register": register,
            "heartbeat": heartbeat,
            "claim": claim,
        })
        .to_string();
        assert!(!combined.contains("qbhr_"));
        assert!(!combined.contains("Authorization"));
    }

    #[test]
    fn rust_worker_request_preview_keeps_token_out_of_payload() {
        let payload =
            runner_register_payload("runner_123", "local_native", Some("host-a".to_string()));
        let request = worker_request_preview(
            "api.infergrade.com",
            "/v1/runners/register",
            payload,
            "qbhr_secret_token",
        )
        .expect("request preview");

        assert_eq!(
            request["url"],
            "https://api.infergrade.com/v1/runners/register"
        );
        assert_eq!(request["method"], "POST");
        assert_eq!(request["has_authorization"], true);
        assert!(!request["payload"].to_string().contains("qbhr_secret_token"));
        assert!(!request.to_string().contains("Authorization"));
    }

    #[test]
    fn rust_worker_response_redacts_header_and_token_echoes() {
        let response = redact_worker_response(
            json!({
                "runner_id": "runner_123",
                "access_token": "qbhr_secret_token",
                "detail": "Authorization Bearer qbhr_secret_token failed",
                "capabilities": {
                    "run_token_supported": true
                }
            }),
            &[String::from("qbhr_secret_token")],
        );

        let combined = response.to_string();
        assert_eq!(response["access_token"], "[redacted]");
        assert_eq!(response["capabilities"]["run_token_supported"], true);
        assert!(!combined.contains("qbhr_secret_token"));
        assert!(!combined.contains("Authorization"));
    }

    #[test]
    fn container_runtime_readiness_keeps_sandboxes_optional() {
        let readiness = container_runtime_readiness();

        assert_eq!(readiness["docker_required_for_first_run"], false);
        assert!(readiness["runtimes"]["docker"].get("cli").is_some());
        assert!(readiness["runtimes"]["docker"].get("daemon").is_some());
        assert_eq!(
            readiness["runtimes"]["docker"]["capability"],
            "advanced_sandboxed_benchmarks"
        );
        assert_eq!(readiness["runtimes"]["podman"]["first_run_required"], false);
    }
}
