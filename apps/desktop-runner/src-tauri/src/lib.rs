mod background;
mod cache_lease;
mod desktop_activity;
mod device_pairing;
mod finish_notifications;
mod gpu_settings;
mod hf_credentials;
mod index_worker;
mod listener;
mod storage_controls;
use gpu_settings::{desktop_gpu_status, set_desktop_gpu_choice};
mod experiments;
mod machine_settings;
mod private_benchmark;
mod run_results;
mod startup;
use device_pairing::{
    begin_runner_device_pairing, cancel_runner_device_pairing, poll_runner_device_pairing,
};
mod model_discovery;
use infergrade_runner_engine::{
    build_hub_json_request, build_pairing_redeem_request, build_run_bundle_upload_request,
    build_run_claim_request, build_run_completion_request, build_support_summary,
    complete_pairing_response, desktop_environment, execute_hub_json_request, hostname,
    install_active_runtime_catalog_target as engine_install_active_runtime_catalog_target,
    install_managed_llama_cpp_runtime as engine_install_managed_llama_cpp_runtime,
    llama_cpp_runtime_status as engine_llama_cpp_runtime_status, native_first_run_bundle_payload,
    normalize_api_url, pairing_error_detail, pairing_status_payload, preferred_execution_mode,
    profile_string, refresh_default_runtime_catalog as engine_refresh_default_runtime_catalog,
    remove_selected_llama_cpp_runtime as engine_remove_selected_llama_cpp_runtime,
    reset_pairing_state,
    run_native_first_run_with_events as engine_run_native_first_run_with_events,
    runner_id_from_profile,
    select_existing_llama_cpp_runtime as engine_select_existing_llama_cpp_runtime,
    send_hub_json_request, validate_hub_path_id, write_native_first_run_artifact,
    write_native_first_run_bundle_payload, HubMethod, LlamaCppRuntime,
    ManagedRuntimeInstallOptions, NativeFirstRunBundleOptions, NativeFirstRunInput,
    NativeFirstRunResult, PairedToken, PairingInput, ProfileStore, RunnerError, RunnerEvent,
    RunnerProfile, RunnerProtocolPingInput, RunnerProtocolPreviewInput, TokenStore,
};
use keyring::{Entry, Error as KeyringError};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};
use url::Url;

const KEYRING_SERVICE: &str = "com.infergrade.runner";
const ACCEPTANCE_KEYRING_SERVICE_PREFIX: &str = "com.infergrade.runner.acceptance.";
const KEYRING_USER: &str = "hub-runner-token";
const SIDECAR_BINARY_NAME: &str = "infergrade-sidecar";
const DESKTOP_SIDECAR_DIAGNOSTIC_COMMANDS: &[&str] =
    &["--version", "desktop-self-test", "desktop-readiness"];
const OBSERVED_RUNTIME_MAX_CAPTURED_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
const OBSERVED_RUNTIME_MAX_ERROR_HINT_BYTES: usize = 1024;
const OBSERVED_RUNTIME_MAX_SECONDS: u64 = 10 * 60;
const OBSERVED_RUNTIME_TERMINATION_GRACE_SECONDS: u64 = 5;
const OBSERVED_RUNTIME_CONTRACT_VERSION: &str = "observed_quick_suite_v1";
const OBSERVED_EVIDENCE_CLAIM_BOUNDARY: &str = "Local observed diagnostic only. The endpoint, runtime build, model artifact, publisher, and quantization are not independently verified. Scores are not comparable, promotion-eligible, recommendation evidence, or headline capability evidence.";
static PAIRING_STATE_LOCK: tokio::sync::RwLock<()> = tokio::sync::RwLock::const_new(());

struct DesktopProfileStore;

impl ProfileStore for DesktopProfileStore {
    /// The file is shared with the Python command line, which keeps the token of
    /// its own pairing in it. That one stays: the app's identity is in its
    /// credential record and needs no file.
    fn save_profile(&self, profile: &RunnerProfile) -> Result<(), RunnerError> {
        if command_line_is_paired() {
            return Ok(());
        }
        let value = serde_json::to_value(profile).map_err(|error| {
            RunnerError::new(
                "profile_serialize_failed",
                format!("could not serialize Runner profile: {error}"),
            )
        })?;
        save_runner_profile(&value)
            .map(|_| ())
            .map_err(|error| RunnerError::new("profile_save_failed", error))
    }

    fn load_profile(&self) -> Result<Option<RunnerProfile>, RunnerError> {
        load_runner_profile()?
            .map(serde_json::from_value)
            .transpose()
            .map_err(|error| {
                RunnerError::new(
                    "profile_parse_failed",
                    format!("could not parse Runner profile: {error}"),
                )
            })
    }

    fn clear_profile(&self) -> Result<bool, RunnerError> {
        if command_line_is_paired() {
            return Ok(false);
        }
        clear_runner_profile()
            .and_then(|value| {
                value
                    .get("removed")
                    .and_then(Value::as_bool)
                    .ok_or_else(|| {
                        "profile reset result did not include removed status".to_string()
                    })
            })
            .map_err(|error| RunnerError::new("profile_clear_failed", error))
    }
}

struct DesktopTokenStore;

impl TokenStore for DesktopTokenStore {
    fn save_runner_token(&self, token: &PairedToken) -> Result<(), RunnerError> {
        save_runner_token_value(token).map_err(|error| RunnerError::new("token_save_failed", error))
    }

    fn load_runner_token(&self) -> Result<Option<PairedToken>, RunnerError> {
        let stored = read_runner_token_entry()
            .map_err(|error| RunnerError::new("token_load_failed", error))?;
        PairedToken::read(&stored.unwrap_or_default())
    }

    fn clear_runner_token(&self) -> Result<bool, RunnerError> {
        let had_token = runner_token_available()
            .map_err(|error| RunnerError::new("token_load_failed", error))?;
        clear_runner_token_value()
            .map(|_| had_token)
            .map_err(|error| RunnerError::new("token_clear_failed", error))
    }
}

fn runner_token_entry() -> Result<Entry, String> {
    let configured_service = env::var("INFERGRADE_ACCEPTANCE_KEYRING_SERVICE").ok();
    let service = acceptance_keyring_service(configured_service.as_deref());
    Entry::new(service, KEYRING_USER)
        .map_err(|error| format!("could not open OS credential store: {error}"))
}

fn acceptance_keyring_service(configured: Option<&str>) -> &str {
    configured
        .map(str::trim)
        .filter(|value| {
            let suffix = value
                .strip_prefix(ACCEPTANCE_KEYRING_SERVICE_PREFIX)
                .unwrap_or("");
            !suffix.is_empty()
                && suffix
                    .chars()
                    .all(|character| character.is_ascii_alphanumeric() || character == '-')
        })
        .unwrap_or(KEYRING_SERVICE)
}

fn is_user_canceled(error: &KeyringError) -> bool {
    let message = error.to_string().to_lowercase();
    message.contains("cancel") || message.contains("user interaction")
}

fn runner_config_dir() -> Result<PathBuf, String> {
    if let Ok(value) = env::var("INFERGRADE_CONFIG_DIR") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    if let Ok(value) = env::var("XDG_CONFIG_HOME") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed).join("infergrade"));
        }
    }
    if cfg!(windows) {
        if let Ok(value) = env::var("APPDATA") {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Ok(PathBuf::from(trimmed).join("infergrade"));
            }
        }
    }
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .map_err(|_| "Could not resolve a home directory for the Runner profile.".to_string())?;
    Ok(PathBuf::from(home).join(".config").join("infergrade"))
}

fn runner_profile_path() -> Result<PathBuf, String> {
    Ok(runner_config_dir()?.join("runner_profile.json"))
}

fn desktop_first_run_artifact_dir() -> Result<PathBuf, String> {
    Ok(runner_config_dir()?
        .join("first-run-artifacts")
        .join("native-first-run"))
}

fn desktop_artifact_cache_dir() -> Result<PathBuf, String> {
    let home = env::var("HOME")
        .or_else(|_| env::var("USERPROFILE"))
        .map_err(|_| "Could not resolve a home directory for the artifact cache.".to_string())?;
    let path = PathBuf::from(home)
        .join(".cache")
        .join("infergrade")
        .join("artifacts");
    fs::create_dir_all(&path).map_err(|error| {
        format!(
            "could not create InferGrade artifact cache at {}: {error}",
            path.display()
        )
    })?;
    Ok(path)
}

fn load_runner_profile() -> Result<Option<Value>, String> {
    let path = runner_profile_path()?;
    match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str::<Value>(&text)
            .map(Some)
            .map_err(|error| format!("could not parse Runner profile: {error}")),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("could not read Runner profile: {error}")),
    }
}

async fn send_worker_json_request(
    api_url: &str,
    path: &str,
    payload: Value,
    token: &PairedToken,
) -> Result<Value, String> {
    let request = build_hub_json_request(HubMethod::Post, api_url, path, Some(payload), None)
        .and_then(|request| request.with_paired_token(token))
        .map_err(|error| error.message().to_string())?;
    let response = send_hub_json_request(&request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted = token.redact(response.body);
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "Hub worker request failed: HTTP {}: {}",
            response.status,
            pairing_error_detail(&redacted).unwrap_or("no detail")
        ));
    }
    Ok(redacted)
}

fn save_runner_profile(profile: &Value) -> Result<PathBuf, String> {
    let path = runner_profile_path()?;
    let parent = path
        .parent()
        .ok_or_else(|| "Runner profile path has no parent directory.".to_string())?;
    fs::create_dir_all(parent)
        .map_err(|error| format!("could not create Runner profile directory: {error}"))?;
    let text = serde_json::to_string_pretty(profile)
        .map_err(|error| format!("could not serialize Runner profile: {error}"))?
        + "\n";
    // Written beside it and then renamed, so that a stop leaves the old profile or
    // the new one and never a part.
    let unfinished = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let written = (|| {
        fs::write(&unfinished, text)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&unfinished, fs::Permissions::from_mode(0o600))?;
        }
        fs::rename(&unfinished, &path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&unfinished);
    }
    written.map_err(|error: std::io::Error| format!("could not save Runner profile: {error}"))?;
    Ok(path)
}

fn clear_runner_profile() -> Result<Value, String> {
    let path = runner_profile_path()?;
    let removed = match fs::remove_file(&path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => return Err(format!("could not remove Runner profile: {error}")),
    };
    Ok(json!({
        "removed": removed,
        "profile_path": path.display().to_string(),
    }))
}

/// The one place that writes the token, always with the Hub that issued it.
fn save_runner_token_value(token: &PairedToken) -> Result<(), String> {
    let record = token.to_stored();
    let entry = runner_token_entry()?;
    match entry.set_password(&record) {
        Ok(()) => Ok(()),
        Err(first_error) if is_user_canceled(&first_error) => {
            Err(format!("credential storage was canceled: {first_error}"))
        }
        Err(first_error) => {
            let _ = entry.delete_credential();
            entry.set_password(&record).map_err(|second_error| {
                format!("could not replace runner token after {first_error}: {second_error}")
            })
        }
    }
}

/// The pairing, held still while a command that cannot wait reads it. Such a
/// command runs on the window's own thread, so it says so instead of waiting.
fn pairing_held_still() -> Result<tokio::sync::RwLockReadGuard<'static, ()>, String> {
    PAIRING_STATE_LOCK
        .try_read()
        .map_err(|_| "This machine's connection is being changed. Try again in a moment.".into())
}

fn runner_token_available() -> Result<bool, String> {
    Ok(read_runner_token_entry()?.is_some())
}

/// Whether the saved profile is the command line's. The app never saves a token there.
fn command_line_is_paired() -> bool {
    load_runner_profile()
        .is_ok_and(|profile| profile_string(profile.as_ref(), "access_token").is_some())
}

/// The profile that the window is shown: the app's own, or none where the saved
/// token cannot be used or the file is about the command line. Writes nothing.
fn shown_profile() -> Result<Option<Value>, String> {
    let saved = load_runner_profile()?;
    if !runner_token_available()? {
        return Ok(saved.filter(|_| !command_line_is_paired()));
    }
    Ok(DesktopTokenStore
        .load_runner_token()
        .ok()
        .flatten()
        .map(|token| token.profile(saved.as_ref())))
}

/// Who this machine is to its Hub: token, Hub and runner. Every request and every
/// child process that needs the token gets it from here, and it opens only for
/// that Hub. The saved profile is asked for none of the three. A token that an
/// earlier version saved without its Hub is refused and left as it is.
fn load_runner_token_value() -> Result<Option<PairedToken>, String> {
    DesktopTokenStore
        .load_runner_token()
        .map_err(|error| error.message().to_string())
}

/// The text in the credential store. To send the token, use `load_runner_token_value`.
fn read_runner_token_entry() -> Result<Option<String>, String> {
    match runner_token_entry()?.get_password() {
        Ok(token) => {
            let token = token.trim().to_string();
            Ok(if token.is_empty() { None } else { Some(token) })
        }
        Err(KeyringError::NoEntry) => Ok(None),
        Err(error) if is_user_canceled(&error) => Ok(None),
        Err(error) => Err(format!("could not load runner token: {error}")),
    }
}

#[tauri::command]
async fn clear_runner_token() -> Result<(), String> {
    // Goes last, when the pairing is free again.
    let _quiet = index_worker::quiet().await?;
    let _pairing_guard = PAIRING_STATE_LOCK.write().await;
    device_pairing::invalidate();
    clear_runner_token_value()
}

fn clear_runner_token_value() -> Result<(), String> {
    match runner_token_entry()?.delete_credential() {
        Ok(()) | Err(KeyringError::NoEntry) => Ok(()),
        Err(error) if is_user_canceled(&error) => Ok(()),
        Err(error) => Err(format!("could not clear runner token: {error}")),
    }
}

#[tauri::command]
fn runner_pairing_status() -> Result<Value, String> {
    let profile_path = runner_profile_path()?;
    let profile = shown_profile()?
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| format!("could not parse Runner profile: {error}"))?;
    let token_available = runner_token_available()?;
    pairing_status_payload(profile, token_available, profile_path.display().to_string())
        .map_err(|error| error.message().to_string())
}

#[tauri::command]
fn worker_protocol_preview(api_url: String) -> Result<Value, String> {
    let profile = shown_profile()?;
    let execution_mode = profile_string(profile.as_ref(), "preferred_execution_mode")
        .unwrap_or_else(|| preferred_execution_mode().to_string());
    let runner_id = runner_id_from_profile(profile.as_ref());
    RunnerProtocolPreviewInput {
        api_url,
        runner_id,
        execution_mode,
        hostname: hostname(),
    }
    .build()
    .and_then(|preview| {
        serde_json::to_value(preview).map_err(|error| {
            RunnerError::new(
                "worker_protocol_preview_serialize_failed",
                format!("could not serialize worker protocol preview: {error}"),
            )
        })
    })
    .map_err(|error| error.message().to_string())
}

#[tauri::command]
async fn worker_protocol_ping(api_url: String) -> Result<Value, String> {
    let (profile, token) = {
        let _pairing_guard = PAIRING_STATE_LOCK.read().await;
        (load_runner_profile()?, load_runner_token_value()?)
    };
    let token = token
        .ok_or_else(|| "Pair this machine before sending Runner register/heartbeat.".to_string())?;
    ping_worker_protocol(&api_url, &token.profile(profile.as_ref()), &token).await
}

async fn ping_worker_protocol(
    api_url: &str,
    profile: &Value,
    token: &PairedToken,
) -> Result<Value, String> {
    let execution_mode = profile_string(Some(profile), "preferred_execution_mode")
        .unwrap_or_else(|| preferred_execution_mode().to_string());
    let runner_id = token.runner_id().to_string();
    let plan = RunnerProtocolPingInput {
        api_url: api_url.to_string(),
        runner_id,
        execution_mode,
        hostname: hostname(),
    }
    .build()
    .map_err(|error| error.message().to_string())?;
    let register_payload = serde_json::to_value(&plan.register)
        .map_err(|error| format!("Could not serialize runner register payload: {error}"))?;
    let heartbeat_payload = serde_json::to_value(&plan.heartbeat)
        .map_err(|error| format!("Could not serialize runner heartbeat payload: {error}"))?;
    let register =
        send_worker_json_request(api_url, &plan.register_endpoint, register_payload, token).await?;
    let heartbeat =
        send_worker_json_request(api_url, &plan.heartbeat_endpoint, heartbeat_payload, token)
            .await?;
    Ok(json!({
        "status": "sent",
        "runner_id": plan.runner_id,
        "execution_mode": plan.execution_mode,
        "register": register,
        "heartbeat": heartbeat,
    }))
}

fn emit_first_run_event(app: &AppHandle, event: RunnerEvent) {
    if let Ok(payload) = serde_json::to_value(event) {
        let _ = app.emit("runner-first-run-event", payload);
    }
}

#[tauri::command]
async fn desktop_sidecar_diagnostic(app: AppHandle, args: Vec<String>) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    if args.is_empty()
        || args
            .iter()
            .any(|arg| !DESKTOP_SIDECAR_DIAGNOSTIC_COMMANDS.contains(&arg.as_str()))
    {
        return Err("unsupported desktop sidecar diagnostic command".to_string());
    }
    let output = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|error| format!("could not prepare Runner sidecar: {error}"))?
        .args(args.iter().map(String::as_str))
        .output()
        .await
        .map_err(|error| format!("could not run Runner sidecar diagnostic: {error}"))?;
    Ok(json!({
        "code": output.status.code().unwrap_or(1),
        "stdout": String::from_utf8_lossy(&output.stdout).to_string(),
        "stderr": String::from_utf8_lossy(&output.stderr).to_string(),
    }))
}

fn is_loopback_host(host: &str) -> bool {
    let normalized = host.trim().to_ascii_lowercase();
    let address_text = normalized
        .strip_prefix('[')
        .and_then(|value| value.strip_suffix(']'))
        .unwrap_or(&normalized);
    if normalized == "localhost" || address_text == "::1" {
        return true;
    }
    address_text
        .parse::<std::net::Ipv4Addr>()
        .map(|address| address.octets()[0] == 127)
        .unwrap_or(false)
}

fn normalize_observed_endpoint(raw: &str) -> Result<String, String> {
    let value = raw.trim();
    if value.is_empty() || value.len() > 512 || value.chars().any(char::is_whitespace) {
        return Err(
            "Observed endpoint is invalid. Use a localhost OpenAI-compatible URL.".to_string(),
        );
    }
    let lower = value.to_ascii_lowercase();
    if (lower.starts_with("http://[") && !lower.starts_with("http://[::1]"))
        || (lower.starts_with("https://[") && !lower.starts_with("https://[::1]"))
    {
        return Err(
            "Observed endpoint is invalid. Use a localhost OpenAI-compatible URL.".to_string(),
        );
    }
    let parsed = Url::parse(value)
        .map_err(|_| "Observed endpoint is invalid. Use a localhost OpenAI-compatible URL.")?;
    let host = parsed.host_str().ok_or_else(|| {
        "Observed endpoint is invalid. Use a localhost OpenAI-compatible URL.".to_string()
    })?;
    if !matches!(parsed.scheme(), "http" | "https")
        || !is_loopback_host(host)
        || parsed.username() != ""
        || parsed.password().is_some()
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("Observed endpoint must be an HTTP localhost URL without credentials or query parameters.".to_string());
    }
    Ok(parsed.to_string())
}

fn normalize_observed_hub_api_url(raw: &str) -> Result<String, String> {
    let normalized = normalize_api_url(raw)?;
    let parsed = Url::parse(&normalized)
        .map_err(|_| "Observed Hub URL is invalid. Use the configured Hub API URL.".to_string())?;
    let host = parsed
        .host_str()
        .ok_or_else(|| "Observed Hub URL must include a host.".to_string())?;
    let hosted = parsed.scheme() == "https" && host.eq_ignore_ascii_case("api.infergrade.com");
    let local = parsed.scheme() == "http" && is_loopback_host(host);
    if (!hosted && !local)
        || parsed.username() != ""
        || parsed.password().is_some()
        || parsed.path() != "/"
        || parsed.query().is_some()
        || parsed.fragment().is_some()
    {
        return Err("Observed Hub URL is not an approved Hub API root.".to_string());
    }
    Ok(parsed.to_string())
}

fn resolve_observed_hub_api_url(
    paired_api_url: Option<&str>,
    handoff_api_url: Option<&str>,
) -> Result<String, String> {
    let paired_api_url = paired_api_url
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            "Pair this machine with Hub before running an observed check.".to_string()
        })?;
    let paired_api_url = normalize_observed_hub_api_url(paired_api_url)?;
    let handoff_api_url = handoff_api_url
        .filter(|value| !value.trim().is_empty())
        .map(normalize_observed_hub_api_url)
        .transpose()?;
    if handoff_api_url
        .as_deref()
        .is_some_and(|value| value != paired_api_url)
    {
        return Err("The observed-run link does not match this Runner's paired Hub.".to_string());
    }
    Ok(paired_api_url)
}

fn append_observed_output(target: &mut Vec<u8>, bytes: &[u8], label: &str) -> Result<(), String> {
    if target.len().saturating_add(bytes.len()) > OBSERVED_RUNTIME_MAX_CAPTURED_OUTPUT_BYTES {
        return Err(format!(
            "Observed Runner {label} output exceeded its safety limit."
        ));
    }
    target.extend_from_slice(bytes);
    Ok(())
}

async fn terminate_observed_child(
    child: CommandChild,
    events: &mut tauri::async_runtime::Receiver<CommandEvent>,
) {
    let _ = child.kill();
    let _ = tokio::time::timeout(
        Duration::from_secs(OBSERVED_RUNTIME_TERMINATION_GRACE_SECONDS),
        async {
            while let Some(event) = events.recv().await {
                if matches!(event, CommandEvent::Terminated(_)) {
                    break;
                }
            }
        },
    )
    .await;
}

fn observed_exit_matches_suite(exit_code: Option<i32>, suite_status: Option<&str>) -> bool {
    matches!(
        (exit_code, suite_status),
        (Some(0), Some("completed")) | (Some(1), Some("failed" | "partial"))
    )
}

fn observed_upload_error_message(message: &str) -> String {
    if message.contains("HTTP 410") {
        "This observed-run link expired. Start a fresh observation in Hub.".to_string()
    } else if message.contains("HTTP 409") {
        "This observation already has a different result. Start a fresh observation in Hub."
            .to_string()
    } else if message.contains("HTTP 401") || message.contains("HTTP 403") {
        "Hub rejected this Runner pairing. Pair this machine again.".to_string()
    } else {
        "Hub could not accept the observed result. Check pairing and try again.".to_string()
    }
}

fn observed_upload_receipt(
    observed_run_id: &str,
    hub_status: u16,
    body: &Value,
) -> Result<Value, String> {
    let observed_run = body
        .get("observed_run")
        .and_then(Value::as_object)
        .ok_or_else(|| "Hub returned an invalid observed upload receipt.".to_string())?;
    let replayed = body
        .pointer("/idempotency/replayed")
        .and_then(Value::as_bool)
        .ok_or_else(|| "Hub returned an invalid observed upload receipt.".to_string())?;
    if observed_run.get("observed_run_id").and_then(Value::as_str) != Some(observed_run_id)
        || observed_run.get("status").and_then(Value::as_str) != Some("completed")
    {
        return Err("Hub returned an invalid observed upload receipt.".to_string());
    }
    Ok(json!({
        "status": "uploaded",
        "hub_status": hub_status,
        "replayed": replayed,
    }))
}

fn exact_observed_object<'a>(
    value: &'a Value,
    keys: &[&str],
    label: &str,
) -> Result<&'a serde_json::Map<String, Value>, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("Observed Runner returned an invalid {label}."))?;
    if object.len() != keys.len() || keys.iter().any(|key| !object.contains_key(*key)) {
        return Err(format!("Observed Runner returned an invalid {label}."));
    }
    Ok(object)
}

fn observed_value_contains_private_data(value: &Value) -> bool {
    match value {
        Value::Object(object) => object.iter().any(|(key, nested)| {
            let lower = key.to_ascii_lowercase();
            let explicitly_safe = matches!(
                lower.as_str(),
                "endpoint"
                    | "models_endpoint"
                    | "max_tokens"
                    | "endpoint_url_recorded"
                    | "credentials_recorded"
                    | "local_paths_recorded"
                    | "raw_outputs_recorded"
            );
            (!explicitly_safe
                && [
                    "url",
                    "path",
                    "token",
                    "secret",
                    "credential",
                    "prompt",
                    "raw",
                ]
                .iter()
                .any(|marker| lower.contains(marker)))
                || observed_value_contains_private_data(nested)
        }),
        Value::Array(items) => items.iter().any(observed_value_contains_private_data),
        Value::String(text) => {
            let lower = text.to_ascii_lowercase();
            lower.contains("://")
                || lower.starts_with("bearer ")
                || lower.starts_with("qbhr_")
                || lower.starts_with("qbhs_")
                || lower.starts_with("igrp_")
                || lower.starts_with("sk-")
                || text.starts_with('/')
                || (text.len() > 2
                    && text.as_bytes()[1] == b':'
                    && matches!(text.as_bytes()[2], b'\\' | b'/'))
        }
        _ => false,
    }
}

fn observed_count(value: Option<&Value>, maximum: u64) -> Option<u64> {
    value
        .and_then(Value::as_u64)
        .filter(|count| *count <= maximum)
}

fn observed_safe_model_label(value: &str) -> bool {
    let lower = value.to_ascii_lowercase();
    !value.is_empty()
        && value.len() <= 512
        && value == value.trim()
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._:+/-".contains(&byte))
        && !value.starts_with('/')
        && !value.starts_with('~')
        && !(value.len() > 2
            && value.as_bytes()[0].is_ascii_alphabetic()
            && value.as_bytes()[1] == b':'
            && matches!(value.as_bytes()[2], b'/' | b'\\'))
        && !value.contains("//")
        && !value
            .chars()
            .any(|character| matches!(character, '?' | '#' | '=' | '@'))
        && !lower.starts_with("file:")
        && value.matches('/').count() <= 1
        && value.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part.as_bytes()[0].is_ascii_alphanumeric()
        })
        && ![".gguf", ".bin", ".safetensors", ".pt", ".pth", ".onnx"]
            .iter()
            .any(|suffix| lower.ends_with(suffix))
        && ![
            "password",
            "passwd",
            "bearer",
            "credential",
            "authorization",
            "api_key",
            "apikey",
            "auth:",
            "key=",
            "token=",
            "token:",
            "secret=",
            "secret:",
        ]
        .iter()
        .any(|marker| lower.contains(marker))
}

fn validate_observed_envelope_shape(envelope: &Value) -> Result<(), String> {
    let object = exact_observed_object(
        envelope,
        &[
            "contract_version",
            "status",
            "suite",
            "protocol_canary",
            "observed_runtime",
            "metrics",
            "case_results",
            "evidence_boundary",
        ],
        "observed result envelope",
    )?;
    if observed_value_contains_private_data(envelope) {
        return Err("Observed Runner result contained private or unbounded data.".to_string());
    }
    let suite = exact_observed_object(
        &object["suite"],
        &[
            "suite_id",
            "tier",
            "generation_policy_id",
            "generation_profile_version",
            "content_pack_benchmark_id",
            "content_pack_fixture_revision",
            "content_pack_full_fixture_sha256",
            "content_pack_full_selection_sha256",
            "selection",
        ],
        "canary suite envelope",
    )?;
    exact_observed_object(
        &suite["selection"],
        &[
            "tier",
            "case_count",
            "selection_digest_algorithm",
            "selection_sha256",
            "coverage",
        ],
        "canary selection",
    )?;
    let canary = exact_observed_object(
        &object["protocol_canary"],
        &[
            "canary_id",
            "status",
            "generation_status",
            "format_valid",
            "answer_correct",
            "parser_code",
            "error_class",
        ],
        "protocol canary",
    )?;
    if canary["format_valid"].as_bool().is_none()
        || canary["answer_correct"].as_bool().is_none()
        || canary["parser_code"].as_str().is_none()
    {
        return Err("Observed Runner returned an invalid protocol canary.".to_string());
    }
    let metrics = exact_observed_object(
        &object["metrics"],
        &[
            "exact_signed_integer_accuracy",
            "correct_count",
            "completed_case_count",
            "expected_case_count",
            "format_invalid_count",
            "generation_failure_count",
            "not_attempted_count",
            "parser_code_counts",
            "generation_failure_code_counts",
            "diagnostic_semantic_candidate_count",
            "diagnostic_semantic_correct_count",
            "diagnostic_semantic_incorrect_count",
            "diagnostic_semantic_unavailable_count",
            "diagnostic_failure_class_counts",
            "failure_denominator_policy",
        ],
        "canary metrics",
    )?;
    exact_observed_object(
        &metrics["failure_denominator_policy"],
        &[
            "model_output_failures",
            "generation_failures",
            "not_attempted",
        ],
        "failure denominator policy",
    )?;
    let expected = observed_count(metrics.get("expected_case_count"), 40)
        .filter(|count| matches!(*count, 5 | 20 | 40))
        .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    let completed = observed_count(metrics.get("completed_case_count"), expected)
        .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    let correct = observed_count(metrics.get("correct_count"), completed)
        .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    for key in [
        "format_invalid_count",
        "not_attempted_count",
        "diagnostic_semantic_candidate_count",
        "diagnostic_semantic_correct_count",
        "diagnostic_semantic_incorrect_count",
        "diagnostic_semantic_unavailable_count",
    ] {
        observed_count(metrics.get(key), expected)
            .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    }
    observed_count(metrics.get("generation_failure_count"), 1)
        .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    let accuracy = metrics
        .get("exact_signed_integer_accuracy")
        .unwrap_or(&Value::Null);
    if let Some(value) = accuracy.as_f64() {
        if !(0.0..=1.0).contains(&value) {
            return Err("Observed Runner returned invalid canary metrics.".to_string());
        }
    } else if !accuracy.is_null() {
        return Err("Observed Runner returned invalid canary metrics.".to_string());
    }
    if completed > 0 && accuracy.is_null() || correct > completed {
        return Err("Observed Runner returned invalid canary metrics.".to_string());
    }
    let cases = object["case_results"]
        .as_array()
        .filter(|items| items.len() == expected as usize)
        .ok_or_else(|| "Observed Runner returned invalid canary case results.".to_string())?;
    for case in cases {
        let case = exact_observed_object(
            case,
            &[
                "case_id",
                "task_id",
                "family",
                "structural_level",
                "variant",
                "state",
                "score",
                "format_valid",
                "parser_code",
                "error_class",
                "diagnostic_semantic_candidate",
                "diagnostic_semantic_candidate_available",
                "diagnostic_semantic_correct",
                "diagnostic_semantic_candidate_code",
                "diagnostic_failure_class",
            ],
            "canary case result",
        )?;
        if case["case_id"].as_str().is_none()
            || case["task_id"].as_str().is_none()
            || case["parser_code"].as_str().is_none()
            || case["diagnostic_semantic_candidate_available"]
                .as_bool()
                .is_none()
        {
            return Err("Observed Runner returned invalid canary case results.".to_string());
        }
        if let Some(score) = case["score"].as_f64() {
            if !(0.0..=1.0).contains(&score) {
                return Err("Observed Runner returned invalid canary case results.".to_string());
            }
        } else if !case["score"].is_null() {
            return Err("Observed Runner returned invalid canary case results.".to_string());
        }
    }
    let runtime = exact_observed_object(
        &object["observed_runtime"],
        &[
            "contract_version",
            "evidence_kind",
            "evidence_lane",
            "verification_status",
            "verified",
            "promotion_eligible",
            "provider",
            "provider_status",
            "endpoint",
            "protocol",
            "generation_profile",
            "identity",
            "claim_boundary",
            "privacy",
            "failure_code",
        ],
        "runtime receipt",
    )?;
    if runtime["contract_version"].as_str() != Some("observed_runtime_v1")
        || runtime["evidence_kind"].as_str() != Some("observed_runtime")
        || runtime["evidence_lane"].as_str() != Some("observed")
        || runtime["verification_status"].as_str() != Some("not_verified")
        || runtime["verified"] != Value::Bool(false)
        || runtime["promotion_eligible"] != Value::Bool(false)
        || runtime["provider_status"].as_str() != Some("compatibility_hint")
        || !matches!(
            runtime["provider"].as_str(),
            Some("ollama" | "lm_studio" | "llama_server" | "vllm" | "tgi" | "unknown")
        )
    {
        return Err("Observed Runner returned an invalid runtime trust boundary.".to_string());
    }
    let endpoint = exact_observed_object(
        &runtime["endpoint"],
        &["network_scope"],
        "runtime endpoint receipt",
    )?;
    if endpoint["network_scope"].as_str() != Some("loopback") {
        return Err("Observed Runner returned an invalid runtime endpoint receipt.".to_string());
    }
    exact_observed_object(
        &runtime["protocol"],
        &["name", "models_endpoint", "chat_completions"],
        "runtime protocol receipt",
    )?;
    let generation = exact_observed_object(
        &runtime["generation_profile"],
        &[
            "profile_version",
            "temperature",
            "max_tokens",
            "stream",
            "thinking_control",
        ],
        "generation receipt",
    )?;
    exact_observed_object(
        &generation["thinking_control"],
        &["requested", "effective"],
        "thinking-control receipt",
    )?;
    let identity = exact_observed_object(
        &runtime["identity"],
        &[
            "reported_model_id",
            "reported_model_ids",
            "reported_model_id_status",
            "reported_model_id_count",
            "withheld_model_id_count",
            "selected_model_id_status",
            "artifact_publisher",
            "quantization",
            "artifact_sha256",
            "runtime_build_id",
            "runtime_bytes",
            "status",
        ],
        "reported runtime identity",
    )?;
    if identity["status"].as_str() != Some("reported_only")
        || [
            "artifact_publisher",
            "quantization",
            "artifact_sha256",
            "runtime_build_id",
            "runtime_bytes",
        ]
        .iter()
        .any(|key| !identity[*key].is_null())
    {
        return Err("Observed Runner returned an unverified runtime identity claim.".to_string());
    }
    let reported_ids = identity["reported_model_ids"]
        .as_array()
        .filter(|values| values.len() <= 64)
        .ok_or_else(|| "Observed Runner returned unsafe reported model labels.".to_string())?;
    let mut unique_reported_ids = std::collections::HashSet::new();
    if reported_ids.iter().any(|value| {
        value
            .as_str()
            .filter(|label| observed_safe_model_label(label))
            .map(|label| !unique_reported_ids.insert(label))
            .unwrap_or(true)
    }) || identity["reported_model_id"]
        .as_str()
        .is_some_and(|label| !observed_safe_model_label(label))
    {
        return Err("Observed Runner returned unsafe reported model labels.".to_string());
    }
    let claim_boundary = exact_observed_object(
        &runtime["claim_boundary"],
        &[
            "artifact_publisher",
            "quantization",
            "artifact_checksum",
            "runtime_build",
            "runtime_bytes",
        ],
        "runtime claim boundary",
    )?;
    if claim_boundary
        .values()
        .any(|value| value.as_str() != Some("unknown"))
    {
        return Err("Observed Runner returned an invalid runtime claim boundary.".to_string());
    }
    let privacy = exact_observed_object(
        &runtime["privacy"],
        &[
            "endpoint_url_recorded",
            "credentials_recorded",
            "local_paths_recorded",
            "raw_outputs_recorded",
        ],
        "runtime privacy receipt",
    )?;
    if privacy.values().any(|value| value != &Value::Bool(false)) {
        return Err("Observed Runner returned an invalid runtime privacy receipt.".to_string());
    }
    let evidence_boundary = exact_observed_object(
        &object["evidence_boundary"],
        &[
            "verification_status",
            "comparison_grade",
            "promotion_eligible",
            "recommendation_eligible",
            "headline_capability_eligible",
            "claim_boundary",
        ],
        "evidence boundary",
    )?;
    if evidence_boundary["verification_status"].as_str() != Some("not_verified")
        || evidence_boundary["comparison_grade"].as_str() != Some("informational_only")
        || evidence_boundary["promotion_eligible"] != Value::Bool(false)
        || evidence_boundary["recommendation_eligible"] != Value::Bool(false)
        || evidence_boundary["headline_capability_eligible"] != Value::Bool(false)
        || evidence_boundary["claim_boundary"].as_str() != Some(OBSERVED_EVIDENCE_CLAIM_BOUNDARY)
    {
        return Err("Observed Runner returned an invalid evidence boundary.".to_string());
    }
    Ok(())
}

fn observed_runtime_envelope_summary(envelope: &Value) -> Result<Value, String> {
    validate_observed_envelope_shape(envelope)?;
    let object = envelope.as_object().expect("shape validated");
    if object.get("contract_version").and_then(Value::as_str)
        != Some(OBSERVED_RUNTIME_CONTRACT_VERSION)
    {
        return Err("Observed Runner returned an unsupported result envelope.".to_string());
    }
    let suite = object
        .get("suite")
        .and_then(Value::as_object)
        .ok_or_else(|| "Observed Runner returned an invalid canary suite envelope.".to_string())?;
    if suite.get("suite_id").and_then(Value::as_str) != Some(OBSERVED_RUNTIME_CONTRACT_VERSION)
        || suite.get("tier").and_then(Value::as_str) != Some("canary")
        || suite
            .get("selection")
            .and_then(Value::as_object)
            .and_then(|selection| selection.get("tier"))
            .and_then(Value::as_str)
            != Some("canary")
    {
        return Err("Observed Runner returned an invalid canary suite envelope.".to_string());
    }
    let receipt = object
        .get("observed_runtime")
        .and_then(Value::as_object)
        .ok_or_else(|| "Observed Runner returned an invalid runtime receipt.".to_string())?;
    if receipt.get("contract_version").and_then(Value::as_str) != Some("observed_runtime_v1")
        || receipt.get("verified") != Some(&Value::Bool(false))
        || receipt.get("promotion_eligible") != Some(&Value::Bool(false))
    {
        return Err(
            "Observed Runner returned a result outside the observed evidence boundary.".to_string(),
        );
    }
    let boundary = object
        .get("evidence_boundary")
        .and_then(Value::as_object)
        .ok_or_else(|| "Observed Runner returned an invalid evidence boundary.".to_string())?;
    if boundary.get("verification_status").and_then(Value::as_str) != Some("not_verified")
        || boundary.get("promotion_eligible") != Some(&Value::Bool(false))
        || boundary.get("recommendation_eligible") != Some(&Value::Bool(false))
    {
        return Err(
            "Observed Runner returned a result outside the observed evidence boundary.".to_string(),
        );
    }
    let metrics = object
        .get("metrics")
        .and_then(Value::as_object)
        .ok_or_else(|| "Observed Runner returned invalid canary metrics.".to_string())?;
    let metric = |key: &str| metrics.get(key).cloned().unwrap_or(Value::Null);
    let failure_code = envelope["protocol_canary"]["error_class"]
        .as_str()
        .or_else(|| envelope["observed_runtime"]["failure_code"].as_str());
    let recovery_hint = match failure_code {
        Some("model_not_available") => {
            match envelope["observed_runtime"]["identity"]["reported_model_id_count"].as_u64() {
                Some(0) => "load_model",
                Some(count) if count > 1 => "serve_one_model",
                _ => "check_loaded_model",
            }
        }
        Some("connection_failed") => "start_local_server",
        Some("timeout") => "check_server_load",
        Some("invalid_response" | "malformed_sse" | "empty_response") => "check_chat_response",
        _ => "review_result",
    };
    Ok(json!({
        "suite_status": object.get("status").cloned().unwrap_or(Value::Null),
        "tier": "canary",
        "recovery_hint": recovery_hint,
        "metrics": {
            "exact_signed_integer_accuracy": metric("exact_signed_integer_accuracy"),
            "correct_count": metric("correct_count"),
            "completed_case_count": metric("completed_case_count"),
            "expected_case_count": metric("expected_case_count"),
            "format_invalid_count": metric("format_invalid_count"),
            "generation_failure_count": metric("generation_failure_count"),
        },
    }))
}

async fn run_observed_sidecar(app: &AppHandle, endpoint: &str) -> Result<Value, String> {
    let command = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|_| "Could not prepare the bundled Runner.".to_string())?
        .args([
            "observe-runtime",
            "--endpoint",
            endpoint,
            "--tier",
            "canary",
        ]);
    let (mut events, child) = command
        .spawn()
        .map_err(|_| "Could not start the bundled Runner observed check.".to_string())?;
    let mut stdout = Vec::new();
    let mut stderr_hint = Vec::new();
    let mut exit_code = None;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(OBSERVED_RUNTIME_MAX_SECONDS);
    loop {
        let event = match tokio::time::timeout_at(deadline, events.recv()).await {
            Ok(Some(event)) => event,
            Ok(None) => break,
            Err(_) => {
                terminate_observed_child(child, &mut events).await;
                return Err("The observed check exceeded its 10-minute safety limit.".to_string());
            }
        };
        match event {
            CommandEvent::Stdout(bytes) => {
                if let Err(error) = append_observed_output(&mut stdout, &bytes, "standard") {
                    terminate_observed_child(child, &mut events).await;
                    return Err(error);
                }
            }
            CommandEvent::Stderr(bytes) => {
                if stderr_hint.len().saturating_add(bytes.len())
                    > OBSERVED_RUNTIME_MAX_ERROR_HINT_BYTES
                {
                    terminate_observed_child(child, &mut events).await;
                    return Err("Observed Runner produced too much diagnostic output.".to_string());
                }
                stderr_hint.extend_from_slice(&bytes);
            }
            CommandEvent::Error(_) => {
                terminate_observed_child(child, &mut events).await;
                return Err("The bundled Runner could not complete the observed check.".to_string());
            }
            CommandEvent::Terminated(payload) => {
                exit_code = payload.code;
                break;
            }
            _ => {}
        }
    }
    if exit_code.is_none() {
        terminate_observed_child(child, &mut events).await;
        return Err(
            "The bundled Runner did not report completion for the observed check.".to_string(),
        );
    }
    let envelope = serde_json::from_slice::<Value>(&stdout)
        .map_err(|_| {
            let hint = String::from_utf8_lossy(&stderr_hint);
            if hint.contains("model_not_available") {
                "This endpoint reports multiple models. Use an endpoint serving only the model you want to evaluate.".to_string()
            } else {
                "The bundled Runner did not return a valid observed result.".to_string()
            }
        })?;
    let summary = observed_runtime_envelope_summary(&envelope)?;
    if !observed_exit_matches_suite(
        exit_code,
        summary.get("suite_status").and_then(Value::as_str),
    ) {
        return Err(
            "The bundled Runner exit status did not match its observed result.".to_string(),
        );
    }
    Ok(json!({"envelope": envelope, "summary": summary}))
}

async fn upload_observed_runtime_result(
    api_url: &str,
    observed_run_id: &str,
    envelope: Value,
    token: &PairedToken,
) -> Result<Value, String> {
    let request = build_hub_json_request(
        HubMethod::Post,
        api_url,
        &format!("/v1/observed-runs/{observed_run_id}/result"),
        Some(json!({"observed_quick_suite": envelope})),
        None,
    )
    .and_then(|request| request.with_paired_token(token))
    .map_err(|_| "The observed result could not be prepared for Hub.".to_string())?;
    let response = execute_hub_json_request(&request)
        .await
        .map_err(|error| observed_upload_error_message(error.message()))?;
    observed_upload_receipt(observed_run_id, response.status, &response.body)
}

fn observed_failure_reason_code(message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("multiple models") || lower.contains("model_not_available") {
        "model_not_available"
    } else if lower.contains("10-minute") || lower.contains("safety limit") {
        "runner_timeout"
    } else if lower.contains("pairing changed") {
        "pairing_changed"
    } else if lower.contains("hub could not accept")
        || lower.contains("upload receipt")
        || lower.contains("observed-run link expired")
        || lower.contains("different result")
    {
        "hub_upload_failed"
    } else if lower.contains("could not prepare")
        || lower.contains("could not start")
        || lower.contains("could not complete")
        || lower.contains("bundled runner")
    {
        "runner_process_failed"
    } else if lower.contains("endpoint") || lower.contains("localhost") {
        "endpoint_unreachable"
    } else {
        "observed_check_failed"
    }
}

fn validate_observed_failure_receipt(
    body: &Value,
    observed_run_id: &str,
    reason_code: &str,
) -> Result<(), String> {
    let observed_run = body
        .get("observed_run")
        .and_then(Value::as_object)
        .ok_or_else(|| "Hub returned an invalid observed failure receipt.".to_string())?;
    if observed_run.get("observed_run_id").and_then(Value::as_str) != Some(observed_run_id)
        || observed_run.get("status").and_then(Value::as_str) != Some("failed")
        || observed_run
            .get("failure_reason_code")
            .and_then(Value::as_str)
            != Some(reason_code)
        || body
            .pointer("/idempotency/replayed")
            .and_then(Value::as_bool)
            .is_none()
    {
        return Err("Hub returned an invalid observed failure receipt.".to_string());
    }
    Ok(())
}

async fn upload_observed_runtime_failure(
    api_url: &str,
    observed_run_id: &str,
    reason_code: &str,
    token: &PairedToken,
) -> Result<(), String> {
    let request = build_hub_json_request(
        HubMethod::Post,
        api_url,
        &format!("/v1/observed-runs/{observed_run_id}/failure"),
        Some(json!({"reason_code": reason_code})),
        None,
    )
    .and_then(|request| request.with_paired_token(token))
    .map_err(|_| "Could not prepare the observed failure callback.".to_string())?;
    let response = execute_hub_json_request(&request)
        .await
        .map_err(|_| "Hub could not accept the observed failure callback.".to_string())?;
    validate_observed_failure_receipt(&response.body, observed_run_id, reason_code)
}

async fn report_observed_failure_best_effort(
    api_url: &str,
    observed_run_id: &str,
    token: &PairedToken,
    message: &str,
) {
    let _ = upload_observed_runtime_failure(
        api_url,
        observed_run_id,
        observed_failure_reason_code(message),
        token,
    )
    .await;
}

#[tauri::command]
async fn run_observed_runtime(
    app: AppHandle,
    endpoint: String,
    observed_run_id: String,
    observed_api_url: Option<String>,
) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    // Pairing mutation takes the write side of this lock. Keeping the read
    // guard through the terminal upload closes the profile/token TOCTOU gap.
    let _pairing_guard = PAIRING_STATE_LOCK.read().await;
    let observed_run_id = validate_hub_path_id(&observed_run_id, "observed_run_id")
        .map_err(|_| "The observed Hub run ID is invalid.".to_string())?;
    let token = load_runner_token_value()?.ok_or_else(|| {
        "Pair this machine with Hub before running an observed check.".to_string()
    })?;
    let api_url = resolve_observed_hub_api_url(Some(token.hub()), observed_api_url.as_deref())?;
    let endpoint = match normalize_observed_endpoint(&endpoint) {
        Ok(endpoint) => endpoint,
        Err(error) => {
            report_observed_failure_best_effort(&api_url, observed_run_id, &token, &error).await;
            return Err(error);
        }
    };
    let sidecar_result = match run_observed_sidecar(&app, &endpoint).await {
        Ok(result) => result,
        Err(error) => {
            report_observed_failure_best_effort(&api_url, observed_run_id, &token, &error).await;
            return Err(error);
        }
    };
    let summary = sidecar_result
        .get("summary")
        .cloned()
        .ok_or_else(|| "The observed Runner result summary is unavailable.".to_string())?;
    let pairing_error = "Runner pairing changed during the observed check. Start it again.";
    let pairing_still_matches = load_runner_token_value()
        .ok()
        .flatten()
        .is_some_and(|current_token| current_token == token);
    if !pairing_still_matches {
        report_observed_failure_best_effort(&api_url, observed_run_id, &token, pairing_error).await;
        return Err(pairing_error.to_string());
    }
    let upload = match upload_observed_runtime_result(
        &api_url,
        observed_run_id,
        sidecar_result
            .get("envelope")
            .cloned()
            .ok_or_else(|| "The observed Runner result envelope is unavailable.".to_string())?,
        &token,
    )
    .await
    {
        Ok(upload) => upload,
        Err(error) => {
            report_observed_failure_best_effort(&api_url, observed_run_id, &token, &error).await;
            return Err(error);
        }
    };
    Ok(json!({
        "status": "uploaded",
        "observed_run_id": observed_run_id,
        "summary": summary,
        "upload": upload,
    }))
}

#[tauri::command]
async fn reset_runner_pairing() -> Result<Value, String> {
    // Goes last, when the pairing is free again.
    let _quiet = index_worker::quiet().await?;
    let _pairing_guard = PAIRING_STATE_LOCK.write().await;
    device_pairing::invalidate();
    let profile_path = runner_profile_path()?;
    reset_pairing_state(
        &DesktopProfileStore,
        &DesktopTokenStore,
        profile_path.display().to_string(),
    )
    .map_err(|error| error.message().to_string())
}

#[tauri::command]
fn llama_cpp_runtime_plan() -> Value {
    engine_llama_cpp_runtime_status()
}

fn hub_run_handoff_summary(run_id: &str, body: &Value) -> Value {
    let run = body.get("run").unwrap_or(&Value::Null);
    let status = run
        .get("status")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let worker_id = run
        .pointer("/worker/worker_id")
        .or_else(|| run.pointer("/worker/id"))
        .cloned()
        .unwrap_or(Value::Null);
    json!({
        "run_id": run_id,
        "status": status,
        "terminal": matches!(status, "completed" | "failed" | "cancelled"),
        "run_config_id": run.get("run_config_id").cloned().unwrap_or(Value::Null),
        "execution_mode": run.get("execution_mode").cloned().unwrap_or(Value::Null),
        "model": run.get("model").cloned().unwrap_or(Value::Null),
        "backend": run.get("backend_engine").cloned().unwrap_or(Value::Null),
        "worker_id": worker_id,
        "current_stage": run.get("current_stage").cloned().unwrap_or(Value::Null),
        "claim_boundary": concat!(
            "This is authenticated Hub assignment state only. Runner Core verifies the exact artifact, ",
            "binds an immutable runtime, and loads the model after claim and before benchmark scoring."
        ),
    })
}

fn hub_run_resume_summary(run_id: &str, body: &Value) -> Value {
    let mut summary = hub_run_handoff_summary(run_id, body);
    summary["resume_requested"] = Value::Bool(true);
    summary
}

#[tauri::command]
async fn reconcile_hub_run_handoff(api_url: String, run_id: String) -> Result<Value, String> {
    let run_id =
        validate_hub_path_id(&run_id, "run_id").map_err(|error| error.message().to_string())?;
    let token = {
        let _pairing_guard = PAIRING_STATE_LOCK.read().await;
        load_runner_token_value()?
    }
    .ok_or_else(|| "Pair with Hub before checking an assigned run.".to_string())?;
    fetch_hub_run_handoff(&api_url, run_id, &token).await
}

async fn fetch_hub_run_handoff(
    api_url: &str,
    run_id: &str,
    token: &PairedToken,
) -> Result<Value, String> {
    let request = build_hub_json_request(
        HubMethod::Get,
        api_url,
        &format!("/v1/runs/{run_id}"),
        None,
        None,
    )
    .and_then(|request| request.with_paired_token(token))
    .map_err(|error| error.message().to_string())?;
    let response = execute_hub_json_request(&request)
        .await
        .map_err(|error| error.message().to_string())?;
    Ok(hub_run_handoff_summary(run_id, &response.body))
}

#[tauri::command]
async fn resume_hub_run(api_url: String, run_id: String) -> Result<Value, String> {
    let run_id =
        validate_hub_path_id(&run_id, "run_id").map_err(|error| error.message().to_string())?;
    let token = {
        let _pairing_guard = PAIRING_STATE_LOCK.read().await;
        load_runner_token_value()?
    }
    .ok_or_else(|| "Pair with Hub before retrying an assigned run.".to_string())?;
    request_hub_run_resume(&api_url, run_id, &token).await
}

async fn request_hub_run_resume(
    api_url: &str,
    run_id: &str,
    token: &PairedToken,
) -> Result<Value, String> {
    let request = build_hub_json_request(
        HubMethod::Post,
        api_url,
        &format!("/v1/runs/{run_id}/resume"),
        Some(json!({})),
        None,
    )
    .and_then(|request| request.with_paired_token(token))
    .map_err(|error| error.message().to_string())?;
    let response = execute_hub_json_request(&request)
        .await
        .map_err(|error| error.message().to_string())?;
    Ok(hub_run_resume_summary(run_id, &response.body))
}

#[tauri::command]
fn select_existing_llama_cpp_runtime(
    runtime_path: Option<String>,
    runtime_id: Option<String>,
) -> Result<Value, String> {
    let cli_path = runtime_path
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let runtime_id = runtime_id
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    engine_select_existing_llama_cpp_runtime(runtime_id.as_deref(), cli_path, None, None)
}

#[tauri::command]
async fn install_managed_llama_cpp_runtime(runtime_id: Option<String>) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    tauri::async_runtime::spawn_blocking(move || {
        engine_install_managed_llama_cpp_runtime(ManagedRuntimeInstallOptions {
            runtime_id: runtime_id
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty()),
            archive_bytes: None,
        })
    })
    .await
    .map_err(|error| format!("managed runtime install task failed: {error}"))?
}

#[tauri::command]
async fn install_required_runtime_catalog_target(
    target_name: String,
    consent_runtime_build_id: String,
) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    let target_name = target_name.trim().to_string();
    let consent_runtime_build_id = consent_runtime_build_id.trim().to_string();
    tauri::async_runtime::spawn_blocking(move || {
        engine_install_active_runtime_catalog_target(&target_name, &consent_runtime_build_id)
    })
    .await
    .map_err(|error| format!("required runtime install task failed: {error}"))?
}

#[tauri::command]
async fn refresh_desktop_runtime_catalog() -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    tauri::async_runtime::spawn_blocking(move || {
        let mut payload = engine_refresh_default_runtime_catalog(None)?;
        payload["platform"] = json!({
            "system": env::consts::OS,
            "arch": env::consts::ARCH,
        });
        Ok(payload)
    })
    .await
    .map_err(|error| format!("runtime catalog refresh task failed: {error}"))?
}

#[tauri::command]
fn remove_selected_llama_cpp_runtime(remove_managed_files: Option<bool>) -> Result<Value, String> {
    engine_remove_selected_llama_cpp_runtime(remove_managed_files.unwrap_or(true))
}

#[tauri::command]
fn desktop_update_installation() -> Value {
    json!({"platform": env::consts::OS, "appimage": cfg!(target_os = "linux") && env::var_os("APPIMAGE").is_some()})
}

async fn cache_action(app: &AppHandle, args: Vec<String>) -> Result<Value, String> {
    let output = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|_| "Could not prepare cache controls.")?
        .args(args)
        .output()
        .await
        .map_err(|_| "Could not run cache controls.")?;
    if !output.status.success() || output.stdout.len() > 2 * 1024 * 1024 {
        return Err("Cache action unavailable. Finish active work and stop listening before clearing space; legacy or external files are preserved.".into());
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|_| "Cache controls returned an invalid response.".into())
}

fn admission_helper_busy() -> &'static std::sync::atomic::AtomicBool {
    static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    &BUSY
}
struct AdmissionHelperGuard {
    _work: background::WorkGuard,
}
impl AdmissionHelperGuard {
    fn begin() -> Result<Self, String> {
        let work = background::WorkGuard::begin()?;
        admission_helper_busy()
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            )
            .map_err(|_| {
                "Admission confirmation is still being supervised. Wait before refreshing."
                    .to_string()
            })?;
        Ok(Self { _work: work })
    }
}
impl Drop for AdmissionHelperGuard {
    fn drop(&mut self) {
        admission_helper_busy().store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

fn admission_projection(value: Value) -> Result<Value, String> {
    let object = value
        .as_object()
        .ok_or("Admission controls returned invalid state.")?;
    if object.len() != 2
        || value["schema_version"] != "infergrade.admission.v1"
        || !value["paused"].is_boolean()
    {
        return Err("Admission controls returned invalid state.".into());
    }
    Ok(json!({"schema_version":"infergrade.admission.v1", "paused":value["paused"]}))
}

async fn hold_admission_until_terminated<G>(
    mut events: tauri::async_runtime::Receiver<CommandEvent>,
    guard: G,
) {
    while let Some(event) = events.recv().await {
        if matches!(event, CommandEvent::Terminated(_)) {
            drop(guard);
            return;
        }
    }
    // Channel loss does not establish process cleanup.
    std::mem::forget(guard);
}

async fn admission_action(app: &AppHandle, action: &str) -> Result<Value, String> {
    let guard = AdmissionHelperGuard::begin()?;
    let (mut events, child) = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|_| "Could not prepare admission controls.")?
        .args(["admission", action, "--json"])
        .env("INFERGRADE_CONFIG_DIR", runner_config_dir()?)
        .spawn()
        .map_err(|_| "Could not start admission controls.")?;
    let mut terminated = false;
    let result = tokio::time::timeout(std::time::Duration::from_secs(45), async {
        let mut output = Vec::new();
        while let Some(event) = events.recv().await {
            match event {
                CommandEvent::Stdout(bytes) => {
                    if output.len() + bytes.len() > 4096 { return Err("Admission controls returned too much output.".to_string()); }
                    output.extend(bytes);
                }
                CommandEvent::Terminated(payload) => {
                    terminated = true;
                    if payload.code != Some(0) { return Err("Could not confirm admission state. New claims may be blocked; refresh and try again.".into()); }
                    let value = serde_json::from_slice(&output).map_err(|_| "Admission controls returned invalid state.")?;
                    return admission_projection(value);
                }
                CommandEvent::Error(_) => return Err("Admission controls could not finish.".into()),
                _ => {},
            }
        }
        Err("Admission controls ended without confirmation.".into())
    }).await;
    match result {
        Ok(Ok(value)) => Ok(value),
        other => {
            let error = match other {
                Ok(Err(error)) => error,
                _ => {
                    "Admission confirmation timed out. Refresh its saved state before trying again."
                        .into()
                }
            };
            if terminated {
                return Err(error);
            }
            // Unix sidecars exec Python in-place; Windows sidecars own a
            // kill-on-close job containing Python. Keep ownership and the exit
            // fence until the same event stream acknowledges termination.
            let kill_failed = child.kill().is_err();
            tauri::async_runtime::spawn(hold_admission_until_terminated(events, guard));
            if kill_failed {
                Err("Could not stop admission confirmation. Runner remains open while cleanup is supervised.".into())
            } else {
                Err(error)
            }
        }
    }
}

#[tauri::command]
async fn desktop_admission_status(app: AppHandle) -> Result<Value, String> {
    admission_action(&app, "status").await
}

#[tauri::command]
async fn set_desktop_admission_paused(app: AppHandle, paused: bool) -> Result<Value, String> {
    admission_action(&app, if paused { "pause" } else { "resume" }).await
}

#[tauri::command]
async fn desktop_model_cache_status(app: AppHandle) -> Result<Value, String> {
    cache_action(
        &app,
        vec!["cache".into(), "--managed-status".into(), "--json".into()],
    )
    .await
}

#[tauri::command]
async fn clear_desktop_model_cache(
    app: AppHandle,
    artifact_id: Option<String>,
) -> Result<Value, String> {
    let _maintenance = background::MaintenanceGuard::begin()?;
    let mut args = vec!["cache".into(), "--clear-unkept".into(), "--json".into()];
    if let Some(id) = artifact_id {
        if id.len() != 64
            || !id
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err("Invalid managed artifact.".into());
        }
        args.extend(["--artifact-id".into(), id]);
    }
    cache_action(&app, args).await
}

#[tauri::command]
async fn set_desktop_model_keep(
    app: AppHandle,
    artifact_id: String,
    keep: bool,
) -> Result<Value, String> {
    if artifact_id.len() != 64
        || !artifact_id
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err("Invalid managed artifact.".into());
    }
    cache_action(
        &app,
        vec![
            "cache".into(),
            "--artifact-id".into(),
            artifact_id,
            "--keep".into(),
            if keep { "yes".into() } else { "no".into() },
            "--json".into(),
        ],
    )
    .await
}

#[tauri::command]
async fn download_starter_gguf(app: AppHandle) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    cache_action(
        &app,
        vec!["cache".into(), "--download-starter".into(), "--json".into()],
    )
    .await
}

fn native_first_run_input(model_path: &str) -> NativeFirstRunInput {
    NativeFirstRunInput {
        model_path: PathBuf::from(model_path.trim()),
        runtime_hint: Some("auto".to_string()),
        prompt: "Write one short sentence that says the local InferGrade runner is ready."
            .to_string(),
        max_tokens: 32,
        upload: false,
    }
}

fn desktop_native_first_run_response(
    input: NativeFirstRunInput,
    runtime: &dyn infergrade_runner_engine::NativeFirstRunRuntime,
    artifact_dir: &PathBuf,
    mut emit: impl FnMut(RunnerEvent),
) -> Result<Value, String> {
    let result = engine_run_native_first_run_with_events(input, runtime, &mut emit)
        .map_err(|error| error.message().to_string())?;
    let bundle_payload = infergrade_runner_engine::native_first_run_bundle_payload(
        &result,
        NativeFirstRunBundleOptions {
            submission_channel: "infergrade_desktop_runner".to_string(),
            ..NativeFirstRunBundleOptions::default()
        },
    );
    let mut payload = json!({
        "status": "completed",
        "uploaded": false,
        "result": result,
    });
    let artifact = write_native_first_run_artifact(artifact_dir, &payload)
        .map_err(|error| error.message().to_string())?;
    payload["artifact"] = serde_json::to_value(artifact).map_err(|error| {
        format!("Could not serialize native first-run artifact metadata: {error}")
    })?;
    let bundle_artifact = write_native_first_run_bundle_payload(artifact_dir, &bundle_payload)
        .map_err(|error| error.message().to_string())?;
    payload["bundle_artifact"] = serde_json::to_value(bundle_artifact).map_err(|error| {
        format!("Could not serialize native first-run bundle artifact metadata: {error}")
    })?;
    Ok(payload)
}

/// The pairing that a first-run result is uploaded with.
async fn first_run_upload_pairing() -> Result<PairedToken, String> {
    let _pairing_guard = PAIRING_STATE_LOCK.read().await;
    load_runner_token_value()?
        .ok_or_else(|| "Pair with Hub before uploading a native first-run result.".to_string())
}

async fn upload_desktop_native_first_run(
    payload: &mut Value,
    artifact_dir: &PathBuf,
    run_id: &str,
    worker_id: Option<&str>,
) -> Result<(), String> {
    let token = first_run_upload_pairing().await?;
    let api_url = token.hub();
    let worker_id = worker_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| token.runner_id().to_string());
    let result: NativeFirstRunResult = serde_json::from_value(payload["result"].clone())
        .map_err(|error| format!("Could not rebuild native first-run result: {error}"))?;
    let claim_request = build_run_claim_request(api_url, run_id, &worker_id, "local_native", None)
        .and_then(|request| request.with_paired_token(&token))
        .map_err(|error| error.message().to_string())?;
    let claim_response = execute_hub_json_request(&claim_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_claim_body = token.redact(claim_response.body.clone());
    let bundle_payload = native_first_run_bundle_payload(
        &result,
        NativeFirstRunBundleOptions {
            submission_channel: "infergrade_desktop_runner".to_string(),
            ..NativeFirstRunBundleOptions::default()
        },
    );
    let upload_request = build_run_bundle_upload_request(api_url, run_id, bundle_payload, None)
        .and_then(|request| request.with_paired_token(&token))
        .map_err(|error| error.message().to_string())?;
    let upload_response = execute_hub_json_request(&upload_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_upload_body = token.redact(upload_response.body.clone());
    let bundle_id = upload_response
        .body
        .get("bundle_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "Hub upload response did not include bundle_id".to_string())?
        .to_string();
    let completion_request = build_run_completion_request(
        api_url,
        run_id,
        &worker_id,
        &bundle_id,
        Some(redacted_upload_body.clone()),
        None,
    )
    .and_then(|request| request.with_paired_token(&token))
    .map_err(|error| error.message().to_string())?;
    let completion_response = execute_hub_json_request(&completion_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_completion_body = token.redact(completion_response.body.clone());
    payload["uploaded"] = Value::Bool(true);
    payload["result"]["uploaded"] = Value::Bool(true);
    payload["upload"] = json!({
        "uploaded": true,
        "run_id": run_id,
        "worker_id": worker_id,
        "bundle_id": bundle_id,
        "claim": redacted_claim_body,
        "server": redacted_upload_body,
        "completion": redacted_completion_body,
    });
    let mut persisted_payload = payload.clone();
    if let Some(entries) = persisted_payload.as_object_mut() {
        entries.remove("artifact");
    }
    let artifact = write_native_first_run_artifact(artifact_dir, &persisted_payload)
        .map_err(|error| error.message().to_string())?;
    payload["artifact"] = serde_json::to_value(artifact).map_err(|error| {
        format!("Could not serialize native first-run artifact metadata: {error}")
    })?;
    payload["artifact"]["uploaded"] = Value::Bool(true);
    Ok(())
}

async fn upload_desktop_native_first_run_bundle_payload(
    payload: &mut Value,
    bundle_payload: Value,
    artifact_dir: &PathBuf,
    run_id: &str,
    worker_id: Option<&str>,
) -> Result<(), String> {
    let token = first_run_upload_pairing().await?;
    let api_url = token.hub();
    let worker_id = worker_id
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| token.runner_id().to_string());
    let claim_request = build_run_claim_request(api_url, run_id, &worker_id, "local_native", None)
        .and_then(|request| request.with_paired_token(&token))
        .map_err(|error| error.message().to_string())?;
    let claim_response = execute_hub_json_request(&claim_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_claim_body = token.redact(claim_response.body.clone());
    let upload_request = build_run_bundle_upload_request(api_url, run_id, bundle_payload, None)
        .and_then(|request| request.with_paired_token(&token))
        .map_err(|error| error.message().to_string())?;
    let upload_response = execute_hub_json_request(&upload_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_upload_body = token.redact(upload_response.body.clone());
    let bundle_id = upload_response
        .body
        .get("bundle_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "Hub upload response did not include bundle_id".to_string())?
        .to_string();
    let completion_request = build_run_completion_request(
        api_url,
        run_id,
        &worker_id,
        &bundle_id,
        Some(redacted_upload_body.clone()),
        None,
    )
    .and_then(|request| request.with_paired_token(&token))
    .map_err(|error| error.message().to_string())?;
    let completion_response = execute_hub_json_request(&completion_request)
        .await
        .map_err(|error| error.message().to_string())?;
    let redacted_completion_body = token.redact(completion_response.body.clone());
    payload["uploaded"] = Value::Bool(true);
    payload["result"]["uploaded"] = Value::Bool(true);
    payload["upload"] = json!({
        "uploaded": true,
        "run_id": run_id,
        "worker_id": worker_id,
        "bundle_id": bundle_id,
        "claim": redacted_claim_body,
        "server": redacted_upload_body,
        "completion": redacted_completion_body,
    });
    let mut persisted_payload = payload.clone();
    if let Some(entries) = persisted_payload.as_object_mut() {
        entries.remove("artifact");
    }
    let artifact = write_native_first_run_artifact(artifact_dir, &persisted_payload)
        .map_err(|error| error.message().to_string())?;
    payload["artifact"] = serde_json::to_value(artifact).map_err(|error| {
        format!("Could not serialize native first-run artifact metadata: {error}")
    })?;
    payload["artifact"]["uploaded"] = Value::Bool(true);
    Ok(())
}

fn mark_desktop_native_first_run_upload_failed(payload: &mut Value, run_id: &str, error: String) {
    payload["uploaded"] = Value::Bool(false);
    payload["result"]["uploaded"] = Value::Bool(false);
    payload["upload"] = json!({
        "uploaded": false,
        "run_id": run_id,
        "error": error,
    });
}

fn artifact_path_under_root(
    path: &str,
    artifact_root: &Path,
    label: &str,
) -> Result<PathBuf, String> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} path is required."));
    }
    let canonical_root = fs::canonicalize(artifact_root).map_err(|error| {
        format!(
            "Could not resolve native first-run artifact directory `{}`: {error}",
            artifact_root.display()
        )
    })?;
    let canonical_path = fs::canonicalize(trimmed)
        .map_err(|error| format!("Could not resolve {label} `{trimmed}`: {error}"))?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(format!(
            "{label} must be inside the native first-run artifact directory."
        ));
    }
    Ok(canonical_path)
}

fn load_json_file(path: &Path, label: &str) -> Result<Value, String> {
    let text = fs::read_to_string(path)
        .map_err(|error| format!("Could not read {label} `{}`: {error}", path.display()))?;
    serde_json::from_str(&text).map_err(|error| format!("Could not parse {label}: {error}"))
}

fn load_retry_first_run_payload(path: &str, artifact_root: &Path) -> Result<Value, String> {
    let path = artifact_path_under_root(path, artifact_root, "native first-run artifact")?;
    let payload = load_json_file(&path, "native first-run artifact")?;
    if payload
        .pointer("/result/evidence_kind")
        .and_then(Value::as_str)
        != Some("native_first_run")
    {
        return Err(
            "Native first-run retry requires a native_first_run result artifact.".to_string(),
        );
    }
    if payload.get("artifact").is_some() {
        return Err("Native first-run artifact must be the persisted local payload, not browser-enriched state.".to_string());
    }
    Ok(payload)
}

fn load_retry_bundle_payload(path: &str, artifact_root: &Path) -> Result<Value, String> {
    let path = artifact_path_under_root(path, artifact_root, "native first-run bundle artifact")?;
    let payload = load_json_file(&path, "native first-run bundle artifact")?;
    if payload.get("results").and_then(Value::as_array).is_none() {
        return Err(
            "Native first-run retry requires a persisted bundle upload payload.".to_string(),
        );
    }
    if payload
        .pointer("/results/0/provenance/source_bundle_origin")
        .and_then(Value::as_str)
        != Some("infergrade_native_first_run")
    {
        return Err(
            "Native first-run retry requires an InferGrade native-first-run bundle.".to_string(),
        );
    }
    Ok(payload)
}

fn desktop_support_summary_for_payload(
    pairing_status: Value,
    first_run_artifact: Option<Value>,
    recent_errors: Vec<String>,
) -> Value {
    build_support_summary(
        Some(env!("CARGO_PKG_VERSION")),
        pairing_status,
        first_run_artifact,
        &recent_errors,
    )
}

#[tauri::command]
fn desktop_support_summary(
    first_run_artifact: Option<Value>,
    recent_errors: Option<Vec<String>>,
) -> Result<Value, String> {
    let pairing_status = runner_pairing_status()?;
    Ok(desktop_support_summary_for_payload(
        pairing_status,
        first_run_artifact,
        recent_errors.unwrap_or_default(),
    ))
}

#[tauri::command]
async fn retry_desktop_native_first_run_upload(
    artifact_path: String,
    bundle_artifact_path: String,
    upload_run_id: String,
    upload_worker_id: Option<String>,
) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    let run_id = upload_run_id.trim().to_string();
    if run_id.is_empty() {
        return Err("Enter a Hub run ID before retrying upload.".to_string());
    }
    let artifact_dir = desktop_first_run_artifact_dir()?;
    let mut payload = load_retry_first_run_payload(&artifact_path, &artifact_dir)?;
    let bundle_payload = load_retry_bundle_payload(&bundle_artifact_path, &artifact_dir)?;
    payload["bundle_artifact"] = json!({
        "path": bundle_artifact_path,
        "format": "infergrade.bundle_upload.v1",
        "uploaded": false,
    });
    if let Err(error) = upload_desktop_native_first_run_bundle_payload(
        &mut payload,
        bundle_payload,
        &artifact_dir,
        &run_id,
        upload_worker_id.as_deref(),
    )
    .await
    {
        mark_desktop_native_first_run_upload_failed(&mut payload, &run_id, error);
    }
    Ok(payload)
}

#[tauri::command]
async fn run_desktop_native_first_run(
    app: AppHandle,
    model_path: String,
    runtime_path: Option<String>,
    upload_run_id: Option<String>,
    upload_worker_id: Option<String>,
) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    let _model_lease = cache_lease::ReadLease::for_managed_model(Path::new(model_path.trim()))?;
    model_discovery::validate_local_gguf(model_path.trim())?;
    let input = native_first_run_input(&model_path);
    let runtime_path = runtime_path
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let artifact_dir = desktop_first_run_artifact_dir()?;
    let local_artifact_dir = artifact_dir.clone();
    let event_app = app.clone();
    let mut result = tauri::async_runtime::spawn_blocking(move || {
        let _model_lease = _model_lease;
        emit_first_run_event(
            &event_app,
            RunnerEvent::BenchmarkProgress {
                benchmark_id: "native_first_run".to_string(),
                message: "Resolving selected llama.cpp runtime.".to_string(),
                progress_percent: Some(1.0),
            },
        );
        let runtime = match LlamaCppRuntime::resolve(runtime_path) {
            Ok(runtime) => runtime,
            Err(message) => {
                emit_first_run_event(
                    &event_app,
                    RunnerEvent::Error {
                        code: "llama_cpp_runtime_unavailable".to_string(),
                        message: message.clone(),
                    },
                );
                return Err(message);
            }
        };
        desktop_native_first_run_response(input, &runtime, &local_artifact_dir, |event| {
            emit_first_run_event(&event_app, event);
        })
    })
    .await
    .map_err(|error| format!("Native first-run task failed: {error}"))??;
    if let Some(run_id) = upload_run_id
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
    {
        if let Err(error) = upload_desktop_native_first_run(
            &mut result,
            &artifact_dir,
            &run_id,
            upload_worker_id.as_deref(),
        )
        .await
        {
            mark_desktop_native_first_run_upload_failed(&mut result, &run_id, error);
        }
    }
    Ok(result)
}

#[tauri::command]
async fn redeem_runner_pairing(
    api_url: String,
    pair_code: String,
    label: Option<String>,
) -> Result<Value, String> {
    // Before the code is used up: a run that does not stop must not cost it.
    let _quiet = index_worker::quiet().await?;
    let pairing_generation = {
        let _guard = PAIRING_STATE_LOCK.write().await;
        device_pairing::invalidate()
    };
    let api_url = normalize_api_url(&api_url)?;
    let payload = build_pairing_redeem_request(
        PairingInput { pair_code, label },
        hostname(),
        preferred_execution_mode(),
        desktop_environment(),
    )
    .map_err(|error| error.message().to_string())?;
    let request = build_hub_json_request(
        HubMethod::Post,
        &api_url,
        "/v1/runner-pairings/redeem",
        Some(
            serde_json::to_value(&payload)
                .map_err(|error| format!("Could not serialize pairing request payload: {error}"))?,
        ),
        None,
    )
    .map_err(|error| error.message().to_string())?;
    let response = infergrade_runner_engine::shared_hub_client()
        .post(request.url)
        .json(&payload)
        .send()
        .await
        .map_err(|error| format!("Could not reach Hub pairing endpoint: {error}"))?;
    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|error| format!("Could not read Hub pairing response: {error}"))?;
    let parsed = serde_json::from_str::<Value>(&text).ok();
    if !status.is_success() {
        let detail = parsed
            .as_ref()
            .and_then(pairing_error_detail)
            .unwrap_or_else(|| text.trim())
            .chars()
            .take(300)
            .collect::<String>();
        return Err(format!(
            "Runner pairing failed: HTTP {}: {detail}",
            status.as_u16()
        ));
    }
    let body = parsed.ok_or_else(|| "Hub pairing response was not valid JSON.".to_string())?;
    let _pairing_guard = PAIRING_STATE_LOCK.write().await;
    if !device_pairing::is_current(pairing_generation) {
        return Err("Pairing changed while this code was being redeemed. Start again.".into());
    }
    let profile_path = runner_profile_path()?;
    complete_pairing_response(
        body,
        &DesktopProfileStore,
        &DesktopTokenStore,
        profile_path.display().to_string(),
    )
    .map(|completion| completion.ui_response)
    .map_err(|error| error.message().to_string())
}

pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window("main") {
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .manage(listener::ListenerProcess::default())
        .manage(private_benchmark::PrivateProcess::default())
        .manage(experiments::Experiments::default())
        .setup(|app| {
            background::initialize(app.handle());
            index_worker::initialize(app.handle());
            Ok(())
        })
        .on_window_event(background::window_event)
        .plugin(tauri_plugin_deep_link::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .invoke_handler(tauri::generate_handler![
            private_benchmark::desktop_private_benchmark_status,
            private_benchmark::start_desktop_private_benchmark,
            private_benchmark::stop_desktop_private_benchmark,
            private_benchmark::desktop_private_benchmark_history,
            private_benchmark::open_desktop_private_report,
            experiments::desktop_experiment_status,
            experiments::check_desktop_experiments,
            experiments::start_desktop_experiment,
            experiments::stop_desktop_experiment,
            index_worker::desktop_index_worker_status,
            index_worker::set_desktop_index_worker,
            index_worker::retry_desktop_index_worker,
            index_worker::pause_desktop_index_worker,
            index_worker::resume_desktop_index_worker,
            index_worker::clear_desktop_index_hold,
            finish_notifications::desktop_notification_status,
            finish_notifications::set_desktop_notifications,
            finish_notifications::notify_desktop_run_completed,
            startup::desktop_startup_status,
            startup::set_desktop_startup,
            background::desktop_background_status,
            background::set_desktop_keep_running,
            clear_runner_token,
            runner_pairing_status,
            listener::listener_start_plan,
            worker_protocol_preview,
            worker_protocol_ping,
            desktop_sidecar_diagnostic,
            run_observed_runtime,
            listener::start_runner_listener,
            listener::stop_runner_listener,
            listener::runner_listener_status,
            reset_runner_pairing,
            llama_cpp_runtime_plan,
            reconcile_hub_run_handoff,
            resume_hub_run,
            install_managed_llama_cpp_runtime,
            install_required_runtime_catalog_target,
            refresh_desktop_runtime_catalog,
            remove_selected_llama_cpp_runtime,
            select_existing_llama_cpp_runtime,
            desktop_update_installation,
            model_discovery::desktop_discovered_models,
            model_discovery::set_desktop_model_folder,
            desktop_activity::desktop_machine_activity,
            run_results::desktop_run_results,
            machine_settings::desktop_machine_name,
            machine_settings::set_desktop_machine_name,
            hf_credentials::desktop_hf_credential_status,
            hf_credentials::save_desktop_hf_credential,
            hf_credentials::clear_desktop_hf_credential,
            desktop_model_cache_status,
            storage_controls::desktop_storage_status,
            storage_controls::set_desktop_download_limit,
            desktop_admission_status,
            desktop_gpu_status,
            set_desktop_gpu_choice,
            set_desktop_admission_paused,
            clear_desktop_model_cache,
            set_desktop_model_keep,
            download_starter_gguf,
            run_desktop_native_first_run,
            retry_desktop_native_first_run_upload,
            desktop_support_summary,
            redeem_runner_pairing,
            begin_runner_device_pairing,
            poll_runner_device_pairing,
            cancel_runner_device_pairing
        ])
        .build(tauri::generate_context!())
        .expect("error while building InferGrade desktop runner")
        .run(background::run_event);
}

#[cfg(test)]
mod tests {
    use super::*;
    use infergrade_runner_engine::{
        claim_run_job_payload, redact_worker_response, runner_heartbeat_payload,
        runner_register_payload, sanitized_runner_profile, ui_pairing_response,
        verify_runtime_download_manifest, worker_request_preview, NativeFirstRunRuntime,
        NativeRuntimeOutput, WINDOWS_CUDA_BINARY_SET, WINDOWS_CUDA_PREVIEW_RUNTIME_ID,
    };
    use std::sync::{Mutex as TestMutex, OnceLock};

    #[test]
    fn admission_state_projection_is_closed_and_boolean() {
        assert_eq!(
            admission_projection(json!({"schema_version":"infergrade.admission.v1","paused":true}))
                .unwrap()["paused"],
            true
        );
        for state in [
            json!({"schema_version":"future","paused":false}),
            json!({"schema_version":"infergrade.admission.v1","paused":0}),
            json!({"schema_version":"infergrade.admission.v1","paused":false,"extra":"private"}),
        ] {
            assert!(admission_projection(state).is_err());
        }
    }

    #[tokio::test]
    async fn admission_cleanup_holds_exit_fence_until_termination_and_on_channel_loss() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        struct Fence(Arc<AtomicBool>);
        impl Drop for Fence {
            fn drop(&mut self) {
                self.0.store(false, Ordering::SeqCst);
            }
        }
        let alive = Arc::new(AtomicBool::new(true));
        let (tx, rx) = tauri::async_runtime::channel(4);
        let handle =
            tauri::async_runtime::spawn(hold_admission_until_terminated(rx, Fence(alive.clone())));
        tx.send(CommandEvent::Error("kill not confirmed".into()))
            .await
            .unwrap();
        tokio::task::yield_now().await;
        assert!(alive.load(Ordering::SeqCst));
        tx.send(CommandEvent::Terminated(
            tauri_plugin_shell::process::TerminatedPayload {
                code: None,
                signal: Some(9),
            },
        ))
        .await
        .unwrap();
        handle.await.unwrap();
        assert!(!alive.load(Ordering::SeqCst));
        let unconfirmed = Arc::new(AtomicBool::new(true));
        let (tx, rx) = tauri::async_runtime::channel(1);
        drop(tx);
        hold_admission_until_terminated(rx, Fence(unconfirmed.clone())).await;
        assert!(unconfirmed.load(Ordering::SeqCst));
    }

    fn env_test_lock() -> &'static TestMutex<()> {
        static LOCK: OnceLock<TestMutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| TestMutex::new(()))
    }

    fn write_test_llama_binary(path: &std::path::Path) {
        #[cfg(windows)]
        {
            static TEST_RUNTIME: OnceLock<PathBuf> = OnceLock::new();
            let source = TEST_RUNTIME.get_or_init(|| {
                let root = env::temp_dir().join(format!(
                    "infergrade-desktop-native-test-runtime-{}",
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
                let status = std::process::Command::new("rustc")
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
            fs::write(path, "#!/bin/sh\necho 'llama-cli version 0.0-test'\n")
                .expect("test llama binary");
            let mut permissions = fs::metadata(path)
                .expect("test binary metadata")
                .permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(path, permissions).expect("test binary executable");
        }
    }

    fn test_llama_binary_extension() -> &'static str {
        if cfg!(windows) {
            ".exe"
        } else {
            ""
        }
    }

    #[test]
    fn acceptance_keyring_service_only_accepts_isolated_namespace() {
        assert_eq!(acceptance_keyring_service(None), KEYRING_SERVICE);
        assert_eq!(
            acceptance_keyring_service(Some("com.infergrade.runner.acceptance.clean-123")),
            "com.infergrade.runner.acceptance.clean-123"
        );
        assert_eq!(
            acceptance_keyring_service(Some("com.infergrade.runner")),
            KEYRING_SERVICE
        );
        assert_eq!(
            acceptance_keyring_service(Some("com.infergrade.runner.acceptance.")),
            KEYRING_SERVICE
        );
        assert_eq!(
            acceptance_keyring_service(Some("com.infergrade.runner.acceptance.bad/value")),
            KEYRING_SERVICE
        );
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
    }

    #[test]
    fn desktop_first_run_input_is_local_native_and_upload_disabled() {
        let input = native_first_run_input(" /tmp/model.gguf ");

        assert_eq!(input.model_path, PathBuf::from("/tmp/model.gguf"));
        assert_eq!(input.runtime_hint.as_deref(), Some("auto"));
        assert_eq!(input.max_tokens, 32);
        assert!(!input.upload);
        assert!(input.prompt.contains("InferGrade runner"));
    }

    struct DesktopFirstRunFakeRuntime;

    impl NativeFirstRunRuntime for DesktopFirstRunFakeRuntime {
        fn run(&self, _input: &NativeFirstRunInput) -> Result<NativeRuntimeOutput, String> {
            Ok(NativeRuntimeOutput {
                runtime_id: "llama.cpp-desktop-test".to_string(),
                stdout: "hello from desktop first-run".to_string(),
                stderr: String::new(),
                exit_code: 0,
                load_time_ms: 10,
                time_to_first_token_ms: 5,
                decode_tokens_per_second: 20.5,
                generated_tokens: 3,
                peak_memory_bytes: None,
            })
        }
    }

    #[test]
    fn desktop_first_run_response_forwards_events_and_keeps_upload_disabled() {
        let model_path = env::temp_dir().join(format!(
            "infergrade-desktop-first-run-{}.gguf",
            std::process::id()
        ));
        fs::write(&model_path, b"fake gguf").expect("model file");
        let input = NativeFirstRunInput {
            model_path: model_path.clone(),
            runtime_hint: Some("auto".to_string()),
            prompt: "hello".to_string(),
            max_tokens: 8,
            upload: false,
        };
        let artifact_dir = env::temp_dir().join(format!(
            "infergrade-desktop-first-run-artifact-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&artifact_dir);
        let mut events = Vec::new();

        let response = desktop_native_first_run_response(
            input,
            &DesktopFirstRunFakeRuntime,
            &artifact_dir,
            |event| {
                events.push(event);
            },
        )
        .expect("desktop response");

        assert_eq!(response["status"], "completed");
        assert_eq!(response["uploaded"], false);
        assert_eq!(response["result"]["uploaded"], false);
        assert_eq!(response["result"]["evidence_kind"], "native_first_run");
        assert_eq!(response["result"]["runtime_id"], "llama.cpp-desktop-test");
        assert_eq!(response["artifact"]["uploaded"], false);
        assert_eq!(
            response["artifact"]["format"],
            "infergrade.native_first_run.v1"
        );
        let artifact_path = response["artifact"]["path"]
            .as_str()
            .expect("artifact path");
        let artifact_text = fs::read_to_string(artifact_path).expect("artifact text");
        let artifact_json: Value = serde_json::from_str(&artifact_text).expect("artifact JSON");
        assert_eq!(artifact_json["result"]["evidence_kind"], "native_first_run");
        assert_eq!(artifact_json["result"]["uploaded"], false);
        assert_eq!(artifact_json.get("artifact"), None);
        assert_eq!(response["bundle_artifact"]["uploaded"], false);
        assert_eq!(
            response["bundle_artifact"]["format"],
            "infergrade.bundle_upload.v1"
        );
        let bundle_path = response["bundle_artifact"]["path"]
            .as_str()
            .expect("bundle artifact path");
        let bundle_text = fs::read_to_string(bundle_path).expect("bundle text");
        let bundle_json: Value = serde_json::from_str(&bundle_text).expect("bundle JSON");
        assert_eq!(
            bundle_json["results"][0]["provenance"]["source_bundle_origin"],
            "infergrade_native_first_run"
        );
        assert_eq!(
            bundle_json["results"][0]["verification"]["verification_level"],
            "experimental"
        );
        assert_eq!(
            bundle_json["results"][0]["derived"]["comparison_grade"],
            "informational_only"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            RunnerEvent::BenchmarkStarted { benchmark_id } if benchmark_id == "native_first_run"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            RunnerEvent::BenchmarkCompleted { benchmark_id } if benchmark_id == "native_first_run"
        )));

        let _ = fs::remove_file(model_path);
        let _ = fs::remove_dir_all(artifact_dir);
    }

    #[test]
    fn desktop_first_run_upload_failure_keeps_local_result_successful() {
        let mut response = json!({
            "status": "completed",
            "uploaded": false,
            "result": {
                "uploaded": false,
                "evidence_kind": "native_first_run"
            },
            "artifact": {
                "path": "/tmp/native-first-run-result.json"
            }
        });

        mark_desktop_native_first_run_upload_failed(
            &mut response,
            "run_upload_failed_123",
            "Hub request failed with HTTP 403: run is not owned by this paired runner".to_string(),
        );

        assert_eq!(response["status"], "completed");
        assert_eq!(response["uploaded"], false);
        assert_eq!(response["result"]["uploaded"], false);
        assert_eq!(response["result"]["evidence_kind"], "native_first_run");
        assert_eq!(response["upload"]["uploaded"], false);
        assert_eq!(response["upload"]["run_id"], "run_upload_failed_123");
        assert!(response["upload"]["error"]
            .as_str()
            .expect("upload error")
            .contains("paired runner"));
    }

    #[test]
    fn desktop_support_summary_uses_runner_engine_and_redacts_first_run_payload() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-desktop-support-runtime-cache-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let summary = desktop_support_summary_for_payload(
            json!({
                "profile": {"status": "present"},
                "token": {"status": "present"}
            }),
            Some(json!({
                "result": {
                    "status": "completed",
                    "evidence_kind": "native_first_run"
                },
                "artifact": {
                    "path": "/tmp/qbhr_desktop_path_secret/native-first-run-result.json"
                },
                "upload": {
                    "uploaded": false,
                    "reason": "Bearer qbhr_desktop_reason_secret",
                    "run_id": "run_desktop_retry"
                }
            })),
            vec!["pairing code IGRP-8421 failed".to_string()],
        );

        assert_eq!(
            summary["export_kind"],
            "infergrade_runner_support_summary_v1"
        );
        assert_eq!(
            summary["first_run"]["upload_status"],
            "not_uploaded_or_failed"
        );
        assert!(summary["next_actions"]
            .as_array()
            .expect("next actions")
            .iter()
            .any(|action| action["action"] == "retry_upload"));
        let rendered = serde_json::to_string(&summary).expect("summary JSON");
        assert!(!rendered.contains("qbhr_desktop_path_secret"));
        assert!(!rendered.contains("qbhr_desktop_reason_secret"));
        assert!(!rendered.contains("IGRP-8421"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn retry_upload_loads_persisted_artifacts_and_rejects_browser_enriched_payloads() {
        let artifact_dir = env::temp_dir().join(format!(
            "infergrade-desktop-retry-artifacts-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&artifact_dir);
        fs::create_dir_all(&artifact_dir).expect("artifact dir");
        let result_path = artifact_dir.join("native-first-run-result.json");
        let bundle_path = artifact_dir.join("native-first-run-bundle.json");
        fs::write(
            &result_path,
            serde_json::to_string_pretty(&json!({
                "status": "completed",
                "uploaded": false,
                "result": {
                    "status": "completed",
                    "uploaded": false,
                    "evidence_kind": "native_first_run"
                }
            }))
            .expect("result JSON"),
        )
        .expect("result artifact");
        fs::write(
            &bundle_path,
            serde_json::to_string_pretty(&json!({
                "results": [
                    {
                        "provenance": {
                            "source_bundle_origin": "infergrade_native_first_run"
                        }
                    }
                ]
            }))
            .expect("bundle JSON"),
        )
        .expect("bundle artifact");

        let payload =
            load_retry_first_run_payload(result_path.to_str().expect("result path"), &artifact_dir)
                .expect("persisted result payload");
        let bundle =
            load_retry_bundle_payload(bundle_path.to_str().expect("bundle path"), &artifact_dir)
                .expect("persisted bundle payload");
        assert_eq!(payload["result"]["evidence_kind"], "native_first_run");
        assert_eq!(
            bundle["results"][0]["provenance"]["source_bundle_origin"],
            "infergrade_native_first_run"
        );

        fs::write(
            &result_path,
            serde_json::to_string_pretty(&json!({
                "result": {
                    "evidence_kind": "native_first_run"
                },
                "artifact": {
                    "path": "/tmp/browser-controlled.json"
                }
            }))
            .expect("forged result JSON"),
        )
        .expect("forged result artifact");
        let error =
            load_retry_first_run_payload(result_path.to_str().expect("result path"), &artifact_dir)
                .expect_err("browser-enriched payload rejected");
        assert!(error.contains("persisted local payload"));

        let outside_path = env::temp_dir().join(format!(
            "infergrade-desktop-retry-outside-{}.json",
            std::process::id()
        ));
        fs::write(
            &outside_path,
            serde_json::to_string_pretty(&json!({
                "result": {
                    "evidence_kind": "native_first_run"
                }
            }))
            .expect("outside JSON"),
        )
        .expect("outside artifact");
        let error = load_retry_first_run_payload(
            outside_path.to_str().expect("outside path"),
            &artifact_dir,
        )
        .expect_err("outside artifact rejected");
        assert!(error.contains("native first-run artifact directory"));
        let _ = fs::remove_file(outside_path);

        let _ = fs::remove_dir_all(artifact_dir);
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
    fn runtime_plan_is_inspection_only_and_recommends_platform_lane() {
        let plan = llama_cpp_runtime_plan();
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
    fn desktop_selects_existing_runtime_through_runner_engine() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-desktop-runtime-cache-{}",
            std::process::id()
        ));
        let runtime_path = env::temp_dir().join(format!(
            "infergrade-desktop-llama-cli-{}{}",
            std::process::id(),
            test_llama_binary_extension()
        ));
        write_test_llama_binary(&runtime_path);
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let selection =
            select_existing_llama_cpp_runtime(Some(runtime_path.display().to_string()), None)
                .expect("runtime selected");

        assert_eq!(selection["status"], "selected");
        assert_eq!(selection["selection"]["source"], "selected_existing");
        assert!(selection["selection"]["runtime_id"]
            .as_str()
            .unwrap_or("")
            .starts_with("llama-cpp-local-"));
        assert_eq!(
            selection["selection"]["runtime_identity_basis"],
            "cli_sha256"
        );
        assert!(selection["message"]
            .as_str()
            .unwrap_or("")
            .contains("No download or install command was run"));

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_file(runtime_path);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn desktop_can_select_windows_cuda_preview_runtime_through_runner_engine() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-desktop-cuda-runtime-cache-{}",
            std::process::id()
        ));
        let runtime_dir = env::temp_dir().join(format!(
            "infergrade-desktop-cuda-runtime-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&runtime_dir);
        fs::create_dir_all(&runtime_dir).expect("runtime dir");
        let cli_path = runtime_dir.join("llama-cli.exe");
        let server_path = runtime_dir.join("llama-server.exe");
        let perplexity_path = runtime_dir.join("llama-perplexity.exe");
        write_test_llama_binary(&cli_path);
        write_test_llama_binary(&server_path);
        write_test_llama_binary(&perplexity_path);
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let selection = select_existing_llama_cpp_runtime(
            Some(cli_path.display().to_string()),
            Some(WINDOWS_CUDA_PREVIEW_RUNTIME_ID.to_string()),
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

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_dir_all(runtime_dir);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn desktop_removes_selected_runtime_through_runner_engine() {
        let _guard = env_test_lock().lock().expect("env lock");
        let runtime_cache_dir = env::temp_dir().join(format!(
            "infergrade-desktop-remove-runtime-cache-{}",
            std::process::id()
        ));
        let previous_cache_dir = env::var("INFERGRADE_RUNTIME_CACHE_DIR").ok();
        env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", &runtime_cache_dir);

        let first = remove_selected_llama_cpp_runtime(Some(true)).expect("no selected runtime");
        assert_eq!(first["status"], "not_selected");
        assert_eq!(first["removed_selection"], false);

        let runtime_path = env::temp_dir().join(format!(
            "infergrade-desktop-remove-llama-cli-{}{}",
            std::process::id(),
            test_llama_binary_extension()
        ));
        write_test_llama_binary(&runtime_path);
        select_existing_llama_cpp_runtime(Some(runtime_path.display().to_string()), None)
            .expect("runtime selected");
        let removed = remove_selected_llama_cpp_runtime(Some(true)).expect("runtime removed");
        assert_eq!(removed["status"], "removed");
        assert_eq!(removed["removed_selection"], true);
        assert_eq!(removed["removed_managed_files"], false);
        assert!(runtime_path.exists());

        if let Some(previous_cache_dir) = previous_cache_dir {
            env::set_var("INFERGRADE_RUNTIME_CACHE_DIR", previous_cache_dir);
        } else {
            env::remove_var("INFERGRADE_RUNTIME_CACHE_DIR");
        }
        let _ = fs::remove_file(runtime_path);
        let _ = fs::remove_dir_all(runtime_cache_dir);
    }

    #[test]
    fn runtime_download_manifest_requires_supply_chain_and_rollback_fields() {
        let valid = json!({
            "runtime_id": "llama-cpp-metal-2026-05",
            "channel": "infergrade_stable",
            "backend": "llama.cpp",
            "upstream": {
                "project": "ggml-org/llama.cpp",
                "tag": "b9050"
            },
            "platform": {
                "system": "macos",
                "arch": "aarch64"
            },
            "archive": {
                "url": "https://downloads.infergrade.com/runtimes/llama-cpp-metal-2026-05.tar.zst",
                "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "signature_url": "https://downloads.infergrade.com/runtimes/llama-cpp-metal-2026-05.tar.zst.minisig"
            },
            "expected_binaries": ["llama-cli", "llama-server", "llama-perplexity"],
            "rollback_runtime_id": "llama-cpp-homebrew-stable-2026-04",
        });
        assert!(verify_runtime_download_manifest(&valid).is_ok());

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
    fn reset_pairing_clears_runner_profile_without_requiring_existing_file() {
        let _guard = env_test_lock().lock().expect("env test lock");
        let temp = env::temp_dir().join(format!("infergrade-reset-test-{}", std::process::id()));
        env::set_var("INFERGRADE_CONFIG_DIR", &temp);
        let first = clear_runner_profile().expect("missing profile is ok");
        assert_eq!(first["removed"], false);

        fs::create_dir_all(&temp).expect("config dir");
        fs::write(temp.join("runner_profile.json"), "{}\n").expect("profile");
        let second = clear_runner_profile().expect("profile removed");
        assert_eq!(second["removed"], true);
        assert!(!temp.join("runner_profile.json").exists());

        env::remove_var("INFERGRADE_CONFIG_DIR");
        let _ = fs::remove_dir_all(temp);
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
    fn desktop_profile_store_does_not_write_token_to_runner_profile_file() {
        let _guard = env_test_lock().lock().expect("env test lock");
        let temp = env::temp_dir().join(format!(
            "infergrade-profile-store-test-{}",
            std::process::id()
        ));
        env::set_var("INFERGRADE_CONFIG_DIR", &temp);
        let profile = RunnerProfile {
            api_url: "https://api.infergrade.com/".to_string(),
            access_token: Some("qbhr_secret".to_string()),
            runner_id: "runner_123".to_string(),
            label: Some("Test runner".to_string()),
            preferred_execution_mode: Some("local_native".to_string()),
            paired_at: None,
            expires_at: None,
            user: None,
        };

        DesktopProfileStore
            .save_profile(&profile)
            .expect("profile saved");
        let path = temp.join("runner_profile.json");
        let text = fs::read_to_string(&path).expect("profile text");
        assert!(!text.contains("qbhr_secret"));
        assert!(!text.contains("access_token"));

        env::remove_var("INFERGRADE_CONFIG_DIR");
        let _ = fs::remove_dir_all(temp);
    }

    #[test]
    fn pairing_status_requires_profile_and_os_token_to_be_ready() {
        let profile = RunnerProfile {
            api_url: "https://api.infergrade.com/".to_string(),
            access_token: None,
            runner_id: "runner_123".to_string(),
            label: Some("Test runner".to_string()),
            preferred_execution_mode: None,
            paired_at: None,
            expires_at: None,
            user: None,
        };
        let path = PathBuf::from("/tmp/infergrade/runner_profile.json");

        let stale_profile =
            pairing_status_payload(Some(profile.clone()), false, path.display().to_string())
                .expect("status");
        assert_eq!(stale_profile["paired"], false);
        assert_eq!(stale_profile["profile"]["status"], "present");
        assert_eq!(stale_profile["token"]["status"], "missing");

        let token_without_profile =
            pairing_status_payload(None, true, path.display().to_string()).expect("status");
        assert_eq!(token_without_profile["paired"], false);
        assert_eq!(token_without_profile["profile"]["status"], "missing");
        assert_eq!(token_without_profile["token"]["status"], "present");

        let ready = pairing_status_payload(Some(profile), true, path.display().to_string())
            .expect("status");
        assert_eq!(ready["paired"], true);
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

    /// What each command that takes a Hub address from the page does with it.
    async fn commands_that_take_a_hub_address(
        api_url: &str,
        token: &PairedToken,
    ) -> Vec<(&'static str, Result<Value, String>)> {
        let profile = json!({"runner_id": "runner_123"});
        vec![
            (
                "worker_protocol_ping",
                ping_worker_protocol(api_url, &profile, token).await,
            ),
            (
                "reconcile_hub_run_handoff",
                fetch_hub_run_handoff(api_url, "run_1", token).await,
            ),
            (
                "resume_hub_run",
                request_hub_run_resume(api_url, "run_1", token).await,
            ),
        ]
    }

    #[tokio::test]
    async fn the_paired_token_does_not_follow_a_hub_address_from_the_page() {
        let stranger = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        stranger.set_nonblocking(true).unwrap();
        let address = stranger.local_addr().unwrap();
        let there = format!("http://{address}");
        for (paired, asked) in [
            ("https://hub.example", there.clone()),
            ("http://127.0.0.1:1", there.clone()),
            (&*there, format!("http://user@{address}")),
            (&*there, format!("{there}\\x")),
        ] {
            let token = PairedToken::new("qbhr_secret_token", paired, "runner_123").unwrap();
            for (command, answer) in commands_that_take_a_hub_address(&asked, &token).await {
                let error = answer.expect_err(command);
                assert!(error.contains("not the Hub"), "{command}: {error}");
                assert!(!error.contains("qbhr_secret_token"));
            }
        }
        assert_eq!(
            stranger.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
            "nothing was sent"
        );
    }

    /// A credential store in memory. No test reads or writes the real one.
    #[derive(Debug)]
    struct TestCredential(String);
    type TestCredentials = TestMutex<std::collections::HashMap<String, Vec<u8>>>;

    fn test_credentials() -> &'static TestCredentials {
        static ITEMS: OnceLock<TestCredentials> = OnceLock::new();
        ITEMS.get_or_init(Default::default)
    }

    /// Everything that was ever written to it, in order.
    fn test_credential_writes() -> &'static TestMutex<Vec<String>> {
        static WRITES: TestMutex<Vec<String>> = TestMutex::new(Vec::new());
        &WRITES
    }

    impl keyring::credential::CredentialApi for TestCredential {
        fn set_secret(&self, secret: &[u8]) -> keyring::Result<()> {
            let mut items = test_credentials().lock().unwrap();
            items.insert(self.0.clone(), secret.to_vec());
            let written = String::from_utf8(secret.to_vec()).unwrap();
            test_credential_writes().lock().unwrap().push(written);
            Ok(())
        }
        fn get_secret(&self) -> keyring::Result<Vec<u8>> {
            let items = test_credentials().lock().unwrap();
            items.get(&self.0).cloned().ok_or(KeyringError::NoEntry)
        }
        fn delete_credential(&self) -> keyring::Result<()> {
            let mut items = test_credentials().lock().unwrap();
            let removed = items.remove(&self.0);
            removed.map(|_| ()).ok_or(KeyringError::NoEntry)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    struct TestCredentialBuilder;

    impl keyring::credential::CredentialBuilderApi for TestCredentialBuilder {
        fn build(
            &self,
            _target: Option<&str>,
            service: &str,
            user: &str,
        ) -> keyring::Result<Box<keyring::Credential>> {
            Ok(Box::new(TestCredential(format!("{service}/{user}"))))
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    /// Runs a test of the saved pairing with a profile folder and a credential store of its own.
    fn with_a_pairing_of_its_own<F: std::future::Future<Output = ()>>(test: impl FnOnce() -> F) {
        let _guard = env_test_lock()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        keyring::set_default_credential_builder(Box::new(TestCredentialBuilder));
        test_credentials().lock().unwrap().clear();
        test_credential_writes().lock().unwrap().clear();
        let folder = env::temp_dir().join(format!("infergrade-pairing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&folder);
        env::set_var("INFERGRADE_CONFIG_DIR", &folder);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| runtime.block_on(test())));
        env::remove_var("INFERGRADE_CONFIG_DIR");
        let _ = fs::remove_dir_all(&folder);
        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    }

    /// A Hub that nobody should speak to.
    fn silent_hub() -> (std::net::TcpListener, String) {
        let hub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        hub.set_nonblocking(true).unwrap();
        let address = format!("http://{}", hub.local_addr().unwrap());
        (hub, address)
    }

    /// A Hub that answers as the real one does for one runner, and keeps what it hears.
    struct AnsweringHub {
        address: String,
        heard: std::sync::Arc<TestMutex<Vec<String>>>,
        closed: std::sync::Arc<std::sync::atomic::AtomicBool>,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    impl AnsweringHub {
        fn open(runner_id: &'static str) -> Self {
            use std::io::{Read, Write};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = format!("http://{}", listener.local_addr().unwrap());
            let heard = std::sync::Arc::new(TestMutex::new(Vec::new()));
            let closed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (hears, closes) = (heard.clone(), closed.clone());
            let thread = std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if closes.load(std::sync::atomic::Ordering::SeqCst) {
                        return;
                    }
                    let (mut stream, mut bytes, mut buffer) =
                        (stream.unwrap(), Vec::new(), [0; 4096]);
                    let request = loop {
                        let count = stream.read(&mut buffer).unwrap();
                        assert!(count > 0);
                        bytes.extend_from_slice(&buffer[..count]);
                        let text = String::from_utf8_lossy(&bytes).to_string();
                        let Some((head, body)) = text.split_once("\r\n\r\n") else {
                            continue;
                        };
                        let length = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length: "))
                            .map_or(0, |size| size.parse().unwrap());
                        if body.len() >= length {
                            break text;
                        }
                    };
                    let path = request.split(' ').nth(1).unwrap();
                    let answer = if path.ends_with("/watch") {
                        json!({"run": {"run_id": "run_1", "target_runner_id": runner_id, "status": "completed"}})
                    } else if path.ends_with("/results") {
                        json!({"schema_version": "hub.run_results.v1", "run_id": "run_1", "results": []})
                    } else if path.ends_with("/name") {
                        json!({"schema_version": "hub.machine_name.v1", "runner": {"runner_id": runner_id, "label": "Study Mac"}})
                    } else if path.starts_with("/v1/runs?") {
                        json!({"runner_id": runner_id, "history_scope": "recent_machine_jobs", "runs": []})
                    } else {
                        json!({"bundle_id": "bundle_1"})
                    }
                    .to_string();
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                        answer.len()
                    )
                    .unwrap();
                    hears.lock().unwrap().push(request);
                }
            });
            Self {
                address,
                heard,
                closed,
                thread: Some(thread),
            }
        }

        fn heard(&self) -> Vec<String> {
            std::mem::take(&mut *self.heard.lock().unwrap())
        }
    }

    impl Drop for AnsweringHub {
        fn drop(&mut self) {
            self.closed.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = std::net::TcpStream::connect(self.address.trim_start_matches("http://"));
            let _ = self.thread.take().map(std::thread::JoinHandle::join);
        }
    }

    fn pairing_answer(api_url: &str, token: &str, runner_id: &str) -> Value {
        json!({"runner_profile": {
            "api_url": api_url, "access_token": token, "runner_id": runner_id
        }})
    }

    fn pair_with(api_url: &str, token: &str, runner_id: &str) {
        let answer = pairing_answer(api_url, token, runner_id);
        complete_pairing_response(answer, &DesktopProfileStore, &DesktopTokenStore, "profile")
            .expect("paired");
    }

    /// What `infergrade pair` writes to the same file. It has no way to the app's
    /// credential item: the command line keeps its token in this file alone.
    fn command_line_pairs_with(api_url: &str) {
        let profile = pairing_answer(api_url, "qbhr_token_of_cli", "runner_cli");
        save_runner_profile(&profile["runner_profile"]).expect("profile written");
    }

    fn profile_file() -> Option<Vec<u8>> {
        fs::read(runner_profile_path().unwrap()).ok()
    }

    fn heard_nothing(hub: &std::net::TcpListener) {
        let nobody = hub.accept().expect_err("nothing was sent");
        assert_eq!(nobody.kind(), std::io::ErrorKind::WouldBlock);
    }

    /// The outcome of every path that takes the saved token, by name. The first
    /// four are asked with the Hub address of the window, the others with none.
    async fn every_path_with_the_saved_token(
        api_url: &str,
    ) -> Vec<(&'static str, Result<(), String>)> {
        let folder = runner_config_dir().unwrap().join("first-run");
        let run = || "run_1".to_string();
        let page = || api_url.to_string();
        let mut payload = json!({"result": {
            "status": "completed", "evidence_kind": "native_first_run", "uploaded": false,
            "model_path": "model.gguf", "runtime_id": "test", "runtime_hint": null,
            "metrics": {"load_time_ms": 1, "time_to_first_token_ms": 1, "decode_tokens_per_second": 1.0,
                "generated_tokens": 1, "peak_memory_bytes": null},
            "stdout_preview": "", "stderr_preview": ""
        }});
        let mut other = payload.clone();
        let observed = async {
            let token = load_runner_token_value()?.ok_or("not paired")?;
            let hub = token.hub().to_string();
            let request = build_hub_json_request(
                HubMethod::Post,
                &hub,
                "/v1/observed-runs/observed_1/failure",
                Some(json!({"reason_code": "observed_check_failed"})),
                None,
            )
            .and_then(|request| request.with_paired_token(&token))
            .map_err(|error| error.message().to_string())?;
            let answer = execute_hub_json_request(&request).await;
            answer
                .map(drop)
                .map_err(|error| error.message().to_string())
        };
        vec![
            ("ping", worker_protocol_ping(page()).await.map(drop)),
            (
                "reconcile",
                reconcile_hub_run_handoff(page(), run()).await.map(drop),
            ),
            ("resume", resume_hub_run(page(), run()).await.map(drop)),
            (
                "listener",
                listener::listener_connection(api_url, "").map(drop),
            ),
            (
                "activity",
                desktop_activity::desktop_machine_activity().await.map(drop),
            ),
            (
                "name",
                machine_settings::desktop_machine_name().await.map(drop),
            ),
            (
                "set name",
                machine_settings::set_desktop_machine_name("Study Mac".into())
                    .await
                    .map(drop),
            ),
            (
                "results",
                run_results::desktop_run_results(run()).await.map(drop),
            ),
            (
                "first run",
                upload_desktop_native_first_run(&mut payload, &folder, "run_1", None).await,
            ),
            (
                "first run again",
                upload_desktop_native_first_run_bundle_payload(
                    &mut other,
                    json!({"manifest": {}, "results": []}),
                    &folder,
                    "run_1",
                    None,
                )
                .await,
            ),
            ("observed run", observed.await),
            (
                "private experiments",
                experiments::worker_connection().map(drop),
            ),
        ]
    }
    const PATHS_WITH_THE_PAGES_ADDRESS: usize = 4;

    /// Every path works with this token as this runner, and nothing of anybody else's is sent.
    async fn every_path_works_as(hub: &AnsweringHub, token: &str, runner_id: &str) {
        for (path, outcome) in every_path_with_the_saved_token(&hub.address).await {
            assert_eq!(outcome, Ok(()), "{path}");
        }
        let requests = hub.heard();
        // The connection check sends two, results two and each first run three.
        assert_eq!(requests.len(), 16);
        let bearer = format!("authorization: Bearer {token}\r\n");
        for request in &requests {
            assert!(request.contains(&bearer), "{request}");
            assert_eq!(request.matches("qbhr_").count(), 1, "{request}");
            for other in ["runner_cli", "runner_before"] {
                assert!(!request.contains(other), "{request}");
            }
        }
        for named in [
            format!("\"runner_id\":\"{runner_id}\""),
            format!("/v1/runners/{runner_id}/heartbeat"),
            format!("/v1/runs?runner_id={runner_id}&"),
            format!("PUT /v1/runners/{runner_id}/name"),
            format!("\"worker_id\":\"{runner_id}\""),
        ] {
            assert!(
                requests.iter().any(|request| request.contains(&named)),
                "{named}"
            );
        }
        let (plan, profile, secret) = listener::listener_connection(&hub.address, "").unwrap();
        assert_eq!(plan["runner_id"], runner_id);
        assert_eq!(profile.unwrap()["runner_id"], runner_id);
        assert_eq!(secret.as_deref(), Some(token));
        let (address, secret) = experiments::worker_connection().unwrap();
        assert_eq!(
            (address.trim_end_matches('/'), &*secret),
            (&*hub.address, token)
        );
        let status = runner_pairing_status().unwrap();
        assert_eq!(status["paired"], true);
        assert_eq!(status["profile"]["profile"]["runner_id"], runner_id);
        assert_eq!(
            status["profile"]["profile"]["api_url"],
            format!("{}/", hub.address)
        );
    }

    /// Asked for another Hub, the paths that take an address say so and send nothing.
    async fn another_hub_is_refused(api_url: &str) {
        let paths = every_path_with_the_saved_token(api_url).await;
        for (path, outcome) in paths.into_iter().take(PATHS_WITH_THE_PAGES_ADDRESS) {
            let error = outcome.expect_err(path);
            assert!(
                error.contains("not the Hub this machine is paired with"),
                "{path}: {error}"
            );
            assert!(!error.contains("qbhr_"), "{path}: {error}");
        }
    }

    #[test]
    fn the_app_stays_itself_whatever_the_command_line_does() {
        with_a_pairing_of_its_own(|| async {
            let (hub_a, (hub_b, b)) = (AnsweringHub::open("runner_app"), silent_hub());
            let a = hub_a.address.clone();
            pair_with(&a, "qbhr_token_of_app", "runner_app");
            every_path_works_as(&hub_a, "qbhr_token_of_app", "runner_app").await;
            let record = read_runner_token_entry().unwrap();

            // Paired with the same Hub, with another one, and unpaired.
            for cli in [Some(&a), Some(&b), None] {
                match cli {
                    Some(hub) => command_line_pairs_with(hub),
                    None => drop(clear_runner_profile().unwrap()),
                }
                let file = profile_file();
                every_path_works_as(&hub_a, "qbhr_token_of_app", "runner_app").await;
                another_hub_is_refused(&b).await;
                hub_a.heard();
                assert_eq!(
                    profile_file(),
                    file,
                    "the command line's file is not touched"
                );
                assert_eq!(read_runner_token_entry().unwrap(), record);
            }
            heard_nothing(&hub_b);
            // A typed token is for the Hub that the person names.
            let (_, _, typed) = listener::listener_connection(&b, "typed").unwrap();
            assert_eq!(typed.as_deref(), Some("typed"));
        });
    }

    #[test]
    fn pairing_and_disconnecting_the_app_leave_the_command_line_paired() {
        with_a_pairing_of_its_own(|| async {
            let hub = AnsweringHub::open("runner_app");
            command_line_pairs_with(&hub.address);
            let file = profile_file().expect("the command line is paired");
            // Its pairing is not the app's.
            let status = runner_pairing_status().unwrap();
            assert_eq!(status["paired"], false);
            assert_eq!(status["profile"]["status"], "missing");
            assert!(experiments::worker_connection().is_err());

            pair_with(&hub.address, "qbhr_token_of_app", "runner_app");
            assert_eq!(profile_file().as_ref(), Some(&file));
            every_path_works_as(&hub, "qbhr_token_of_app", "runner_app").await;

            let reset = reset_runner_pairing().await.expect("reset");
            assert_eq!(reset["token_cleared"], true);
            assert_eq!(reset["profile"]["removed"], false);
            assert_eq!(profile_file(), Some(file));
            assert!(!runner_token_available().unwrap());
            let status = runner_pairing_status().unwrap();
            assert_eq!(status["profile"]["status"], "missing");

            // Without the command line, the app's own profile goes with its token.
            clear_runner_profile().unwrap();
            pair_with(&hub.address, "qbhr_token_of_app", "runner_app");
            assert!(profile_file().is_some());
            let reset = reset_runner_pairing().await.expect("reset");
            assert_eq!(reset["profile"]["removed"], true);
            assert_eq!(profile_file(), None);
        });
    }

    const OFFICIAL_HUB: &str = "https://api.infergrade.com";

    /// Runner 0.4.1 stored the bare token, and after it the profile without the
    /// token as indented JSON and a line end (`complete_pairing_response`,
    /// `save_runner_token_value` and `save_runner_profile` at tag v0.4.1).
    fn version_0_4_1_stores_the_token(token: &str) {
        runner_token_entry().unwrap().set_password(token).unwrap();
    }

    fn version_0_4_1_stores_the_profile(api_url: &str, runner_id: &str) {
        let profile: RunnerProfile = serde_json::from_value(json!({
            "api_url": api_url,
            "access_token": "qbhr_never_in_this_file",
            "runner_id": runner_id,
            "label": "Study Mac",
            "preferred_execution_mode": "local_native",
            "paired_at": "2026-12-20T10:00:00Z",
            "expires_at": "2027-12-20T10:00:00Z",
            "user": {"user_id": "user_1", "handle": "fixture"}
        }))
        .unwrap();
        let text =
            serde_json::to_string_pretty(&serde_json::to_value(profile).unwrap()).unwrap() + "\n";
        assert!(!text.contains("qbhr_"));
        let path = runner_profile_path().unwrap();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, text).unwrap();
    }

    /// Every path refuses, the window is told to connect again, and neither the
    /// item nor the file beside it has changed.
    async fn an_earlier_versions_token_is_left_alone(token: &str, pages: &[&str]) {
        let stored = || runner_token_entry().unwrap().get_password().unwrap();
        assert_eq!(stored(), token);
        let file = profile_file();
        test_credential_writes().lock().unwrap().clear();
        // First, so that a mistake here asks no real Hub below.
        let error = load_runner_token_value().unwrap_err();
        assert_eq!(
            error,
            "An earlier version saved this connection without its Hub. Pair this Runner again."
        );
        for page in pages {
            for (path, outcome) in every_path_with_the_saved_token(page).await {
                assert_eq!(outcome, Err(error.clone()), "{path}");
            }
            let plan = listener::listener_start_plan(page.to_string(), false).unwrap();
            assert_eq!(plan["can_start"], false);
        }
        // A token without a profile: the window offers "Reconnect this machine".
        let status = runner_pairing_status().unwrap();
        assert_eq!(status["paired"], false);
        assert_eq!(status["token"]["status"], "present");
        assert_eq!(status["profile"]["status"], "missing");
        assert!(!status.to_string().contains("qbhr_"));
        assert!(test_credential_writes().lock().unwrap().is_empty());
        assert_eq!(stored(), token);
        assert_eq!(profile_file(), file);
    }

    #[test]
    fn a_token_of_an_earlier_version_is_never_used_and_never_changed() {
        with_a_pairing_of_its_own(|| async {
            let (hub, own) = silent_hub();
            let pages = [&*own, OFFICIAL_HUB];
            version_0_4_1_stores_the_token("qbhr_earlier");
            an_earlier_versions_token_is_left_alone("qbhr_earlier", &pages).await;
            for profile_of in [OFFICIAL_HUB, &own] {
                version_0_4_1_stores_the_profile(profile_of, "runner_earlier");
                an_earlier_versions_token_is_left_alone("qbhr_earlier", &pages).await;
            }
            for paired_with in [OFFICIAL_HUB, &own] {
                command_line_pairs_with(paired_with);
                an_earlier_versions_token_is_left_alone("qbhr_earlier", &pages).await;
            }
            // Even the same token beside an address says nothing about who issued it.
            let same = pairing_answer(OFFICIAL_HUB, "qbhr_earlier", "runner_earlier");
            save_runner_profile(&same["runner_profile"]).unwrap();
            an_earlier_versions_token_is_left_alone("qbhr_earlier", &pages).await;
            heard_nothing(&hub);

            // Pairing replaces it, with one write.
            clear_runner_profile().unwrap();
            let hub = AnsweringHub::open("runner_app");
            pair_with(&hub.address, "qbhr_token_of_app", "runner_app");
            assert_eq!(test_credential_writes().lock().unwrap().len(), 1);
            every_path_works_as(&hub, "qbhr_token_of_app", "runner_app").await;

            // So does disconnecting, which a person asks for.
            version_0_4_1_stores_the_token("qbhr_earlier");
            assert_eq!(reset_runner_pairing().await.unwrap()["token_cleared"], true);
            assert!(!runner_token_available().unwrap());
        });
    }

    #[test]
    fn a_pairing_that_version_0_4_1_did_not_finish_is_not_guessed_at() {
        with_a_pairing_of_its_own(|| async {
            let (hub, own) = silent_hub();
            // Paired with this Hub, then with another or the same one, and stopped
            // after the new token and before its profile. Nothing stored tells which.
            for before in [OFFICIAL_HUB, &own] {
                version_0_4_1_stores_the_token("qbhr_before");
                version_0_4_1_stores_the_profile(before, "runner_before");
                version_0_4_1_stores_the_token("qbhr_after");
                an_earlier_versions_token_is_left_alone("qbhr_after", &[OFFICIAL_HUB, &own]).await;
            }
            heard_nothing(&hub);
        });
    }

    /// The three commands and the listener alone, where the paired Hub is a real one.
    async fn another_hub_is_refused_by_the_commands(api_url: &str) {
        let run = || "run_1".to_string();
        for outcome in [
            worker_protocol_ping(api_url.into()).await.map(drop),
            reconcile_hub_run_handoff(api_url.into(), run())
                .await
                .map(drop),
            resume_hub_run(api_url.into(), run()).await.map(drop),
            listener::listener_connection(api_url, "").map(drop),
        ] {
            assert!(outcome.unwrap_err().contains("not the Hub"));
        }
    }

    #[test]
    fn pairing_again_replaces_token_hub_and_runner_as_one_item() {
        with_a_pairing_of_its_own(|| async {
            let ((hub_a, a), (hub_b, b)) = (silent_hub(), silent_hub());
            let pairings = [
                (&a, "qbhr_first", "runner_1"),
                (&a, "qbhr_second", "runner_2"),
                (&b, "qbhr_third", "runner_3"),
            ];
            for (hub, token, runner_id) in pairings {
                pair_with(hub, token, runner_id);
            }
            let writes = test_credential_writes().lock().unwrap().clone();
            let expected = pairings.map(|(hub, token, runner)| {
                PairedToken::new(token, hub, runner).unwrap().to_stored()
            });
            assert_eq!(writes, expected);
            // The old Hub is another Hub now.
            another_hub_is_refused_by_the_commands(&a).await;
            heard_nothing(&hub_a);
            heard_nothing(&hub_b);
        });
    }

    #[test]
    fn a_pairing_that_stopped_halfway_is_whole_in_its_record() {
        struct FailingProfileStore;
        impl ProfileStore for FailingProfileStore {
            fn save_profile(&self, _profile: &RunnerProfile) -> Result<(), RunnerError> {
                Err(RunnerError::new("profile_save_failed", "the disk is full"))
            }
            fn load_profile(&self) -> Result<Option<RunnerProfile>, RunnerError> {
                DesktopProfileStore.load_profile()
            }
            fn clear_profile(&self) -> Result<bool, RunnerError> {
                DesktopProfileStore.clear_profile()
            }
        }
        with_a_pairing_of_its_own(|| async {
            let hub = AnsweringHub::open("runner_new");
            let (hub_old, old) = silent_hub();
            // The app stops after the credential item and before the profile, once
            // with an old profile of the same Hub and once with one of another.
            for before in [&hub.address, &old] {
                pair_with(before, "qbhr_token_before", "runner_before");
                let new = PairedToken::new("qbhr_token_new", &hub.address, "runner_new").unwrap();
                DesktopTokenStore.save_runner_token(&new).unwrap();
                every_path_works_as(&hub, "qbhr_token_new", "runner_new").await;
            }
            // The profile cannot be written: no token stays, neither old nor new.
            let answer = pairing_answer(&old, "qbhr_token_other", "runner_other");
            complete_pairing_response(answer, &FailingProfileStore, &DesktopTokenStore, "profile")
                .expect_err("profile not written");
            assert!(!runner_token_available().unwrap());
            for (path, outcome) in every_path_with_the_saved_token(&old).await {
                outcome.expect_err(path);
            }
            assert!(hub.heard().is_empty());
            heard_nothing(&hub_old);
        });
    }

    #[test]
    fn a_start_during_a_pairing_gets_one_pairing_and_never_a_mixture() {
        with_a_pairing_of_its_own(|| async {
            let pairings = [
                ("https://a.example", "qbhr_a", "runner_a"),
                ("https://b.example", "qbhr_b", "runner_b"),
            ];
            pair_with("https://a.example", "qbhr_a", "runner_a");
            let done = std::sync::atomic::AtomicBool::new(false);
            let ordering = std::sync::atomic::Ordering::SeqCst;
            let mut started = 0;
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    for turn in 0..200 {
                        let _changing = PAIRING_STATE_LOCK.blocking_write();
                        let (hub, token, runner) = pairings[turn % 2];
                        pair_with(hub, token, runner);
                    }
                    done.store(true, ordering);
                });
                while !done.load(ordering) || started == 0 {
                    let whole = |hub: &str, runner: Option<&str>, token: &str| {
                        let hub = hub.trim_end_matches('/');
                        let one = pairings.iter().any(|(a, b, c)| {
                            *a == hub && *b == token && runner.is_none_or(|runner| runner == *c)
                        });
                        assert!(one, "a mixture for {hub} and {runner:?}");
                    };
                    match experiments::worker_connection() {
                        Ok((hub, token)) => {
                            whole(&hub, None, &token);
                            started += 1;
                        }
                        Err(error) => assert!(error.contains("is being changed"), "{error}"),
                    }
                    match listener::listener_connection("https://b.example", "") {
                        Ok((plan, _, token)) => {
                            let hub = plan["api_url"].as_str().unwrap();
                            whole(hub, plan["runner_id"].as_str(), &token.unwrap());
                            started += 1;
                        }
                        // Paired with the other Hub at that moment.
                        Err(error) => assert!(
                            error.contains("is being changed") || error.contains("not the Hub"),
                            "{error}"
                        ),
                    }
                }
            });
            assert!(started > 0);
        });
    }

    #[test]
    fn a_start_reads_no_pairing_while_it_changes_and_holds_it_no_longer() {
        with_a_pairing_of_its_own(|| async {
            pair_with("https://hub.example", "qbhr_token", "runner_a");
            let changing = PAIRING_STATE_LOCK.write().await;
            let starts = [
                listener::listener_connection("https://hub.example", "").map(drop),
                experiments::worker_connection().map(drop),
            ];
            for outcome in starts {
                assert!(outcome.unwrap_err().contains("is being changed"));
            }
            drop(changing);
            listener::listener_connection("https://hub.example", "").unwrap();
            experiments::worker_connection().unwrap();
        });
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
    fn observed_endpoint_and_hub_url_validation_stay_loopback_or_approved() {
        assert_eq!(
            normalize_observed_endpoint("http://127.0.0.1:8000/v1").expect("loopback endpoint"),
            "http://127.0.0.1:8000/v1"
        );
        assert!(normalize_observed_endpoint("https://example.com/v1").is_err());
        assert!(normalize_observed_endpoint("http://localhost:8000/v1?model=x").is_err());
        assert!(normalize_observed_endpoint("http://localhost:8000@127.0.0.1/v1").is_err());
        assert_eq!(
            normalize_observed_endpoint("http://[::1]:8000/v1").expect("IPv6 loopback endpoint"),
            "http://[::1]:8000/v1"
        );
        assert!(normalize_observed_endpoint("http://[0:0:0:0:0:0:0:1]:8000/v1").is_err());
        assert!(normalize_observed_endpoint("http://localhost.:8000/v1").is_err());
        assert_eq!(
            normalize_observed_hub_api_url("https://api.infergrade.com")
                .expect("approved Hub root"),
            "https://api.infergrade.com/"
        );
        assert!(normalize_observed_hub_api_url("https://evil.example").is_err());
        assert!(normalize_observed_hub_api_url("http://localhost:8000/api").is_err());
        assert_eq!(
            normalize_observed_hub_api_url("http://[::1]:8000").expect("IPv6 loopback Hub root"),
            "http://[::1]:8000/"
        );
    }

    #[test]
    fn observed_hub_upload_uses_paired_profile_and_rejects_mismatched_handoffs() {
        assert_eq!(
            resolve_observed_hub_api_url(
                Some("https://api.infergrade.com"),
                Some("https://api.infergrade.com/")
            )
            .expect("matching Hub handoff"),
            "https://api.infergrade.com/"
        );
        assert!(resolve_observed_hub_api_url(None, Some("https://api.infergrade.com")).is_err());
        assert!(resolve_observed_hub_api_url(
            Some("https://api.infergrade.com"),
            Some("http://127.0.0.1:8000")
        )
        .is_err());
    }

    #[test]
    fn observed_envelope_summary_requires_canary_boundary_and_excludes_private_fields() {
        let case = json!({
            "case_id": "case-1",
            "task_id": "task-1",
            "family": "state_reconciliation",
            "structural_level": "foundation",
            "variant": "alpha",
            "state": "scored",
            "score": 1.0,
            "format_valid": true,
            "parser_code": "exact_signed_integer",
            "error_class": null,
            "diagnostic_semantic_candidate": 1,
            "diagnostic_semantic_candidate_available": true,
            "diagnostic_semantic_correct": true,
            "diagnostic_semantic_candidate_code": "available",
            "diagnostic_failure_class": null
        });
        let envelope = json!({
            "contract_version": "observed_quick_suite_v1",
            "status": "completed",
            "suite": {
                "suite_id": "observed_quick_suite_v1",
                "tier": "canary",
                "generation_policy_id": "observed_quick_generation_v1",
                "generation_profile_version": "quick_generation_v1",
                "content_pack_benchmark_id": "reasoning_constraint_stress_v2_content_v1",
                "content_pack_fixture_revision": "fixture-v1",
                "content_pack_full_fixture_sha256": "a".repeat(64),
                "content_pack_full_selection_sha256": "b".repeat(64),
                "selection": {
                    "tier": "canary",
                    "case_count": 5,
                    "selection_digest_algorithm": "sorted_json_string_array_sha256_v1",
                    "selection_sha256": "c".repeat(64),
                    "coverage": {}
                }
            },
            "protocol_canary": {
                "canary_id": "strict_terminal_integer_canary_v1",
                "status": "passed",
                "generation_status": "completed",
                "format_valid": true,
                "answer_correct": true,
                "parser_code": "exact_signed_integer",
                "error_class": null
            },
            "observed_runtime": {
                "contract_version": "observed_runtime_v1",
                "evidence_kind": "observed_runtime",
                "evidence_lane": "observed",
                "verification_status": "not_verified",
                "verified": false,
                "promotion_eligible": false,
                "endpoint": {"network_scope": "loopback"},
                "provider": "unknown",
                "provider_status": "compatibility_hint",
                "protocol": {
                    "name": "openai_chat_completions_v1",
                    "models_endpoint": "compatible",
                    "chat_completions": "compatible"
                },
                "generation_profile": {
                    "profile_version": "quick_generation_v1",
                    "temperature": 0,
                    "max_tokens": 64,
                    "stream": false,
                    "thinking_control": {"requested": true, "effective": "not_verified"}
                },
                "identity": {
                    "reported_model_id": "qwen3.5:9b",
                    "reported_model_ids": ["qwen3.5:9b"],
                    "reported_model_id_status": "reported",
                    "reported_model_id_count": 1,
                    "withheld_model_id_count": 0,
                    "selected_model_id_status": "reported",
                    "artifact_publisher": null,
                    "quantization": null,
                    "artifact_sha256": null,
                    "runtime_build_id": null,
                    "runtime_bytes": null,
                    "status": "reported_only"
                },
                "claim_boundary": {
                    "artifact_publisher": "unknown",
                    "quantization": "unknown",
                    "artifact_checksum": "unknown",
                    "runtime_build": "unknown",
                    "runtime_bytes": "unknown"
                },
                "privacy": {
                    "endpoint_url_recorded": false,
                    "credentials_recorded": false,
                    "local_paths_recorded": false,
                    "raw_outputs_recorded": false
                },
                "failure_code": null
            },
            "metrics": {
                "exact_signed_integer_accuracy": 1.0,
                "correct_count": 5,
                "completed_case_count": 5,
                "expected_case_count": 5,
                "format_invalid_count": 0,
                "generation_failure_count": 0,
                "not_attempted_count": 0,
                "parser_code_counts": {"exact_signed_integer": 5},
                "generation_failure_code_counts": {},
                "diagnostic_semantic_candidate_count": 5,
                "diagnostic_semantic_correct_count": 5,
                "diagnostic_semantic_incorrect_count": 0,
                "diagnostic_semantic_unavailable_count": 0,
                "diagnostic_failure_class_counts": {},
                "failure_denominator_policy": {
                    "model_output_failures": "scored_zero",
                    "generation_failures": "excluded_unscored",
                    "not_attempted": "excluded_unscored"
                }
            },
            "case_results": [case.clone(), case.clone(), case.clone(), case.clone(), case],
            "evidence_boundary": {
                "verification_status": "not_verified",
                "comparison_grade": "informational_only",
                "promotion_eligible": false,
                "recommendation_eligible": false,
                "headline_capability_eligible": false,
                "claim_boundary": OBSERVED_EVIDENCE_CLAIM_BOUNDARY
            }
        });
        let summary = observed_runtime_envelope_summary(&envelope).expect("summary");
        assert_eq!(summary["tier"], "canary");
        assert_eq!(summary["metrics"]["correct_count"], 5);
        assert!(!summary.to_string().contains("127.0.0.1"));
        for (count, expected) in [
            (0, "load_model"),
            (1, "check_loaded_model"),
            (2, "serve_one_model"),
        ] {
            let mut failed = envelope.clone();
            failed["status"] = json!("failed");
            failed["protocol_canary"]["error_class"] = json!("model_not_available");
            failed["observed_runtime"]["identity"]["reported_model_id_count"] = json!(count);
            let summary = observed_runtime_envelope_summary(&failed).expect("failure summary");
            assert_eq!(summary["recovery_hint"], expected);
            assert!(!summary.to_string().contains("qwen3.5"));
        }
        let mut failed = envelope.clone();
        failed["status"] = json!("failed");
        failed["protocol_canary"]["error_class"] = json!("unknown-detail");
        let summary = observed_runtime_envelope_summary(&failed).expect("unknown failure summary");
        assert_eq!(summary["recovery_hint"], "review_result");
        assert!(!summary.to_string().contains("unknown-detail"));
        for (code, expected) in [
            ("timeout", "check_server_load"),
            ("invalid_response", "check_chat_response"),
            ("connection_failed", "start_local_server"),
        ] {
            let mut partial = envelope.clone();
            partial["status"] = json!("partial");
            partial["observed_runtime"]["failure_code"] = json!(code);
            let summary = observed_runtime_envelope_summary(&partial).expect("partial summary");
            assert_eq!(summary["recovery_hint"], expected);
        }
        let mut private = envelope.clone();
        private["suite"]["selection"]["coverage"]["private_path"] =
            Value::String("/Users/example/model.gguf".to_string());
        assert!(observed_runtime_envelope_summary(&private).is_err());
        let mut malformed = envelope.clone();
        malformed["metrics"]["completed_case_count"] = Value::String("five".to_string());
        assert!(observed_runtime_envelope_summary(&malformed).is_err());
        let mut non_loopback = envelope.clone();
        non_loopback["observed_runtime"]["endpoint"]["network_scope"] =
            Value::String("network".to_string());
        assert!(observed_runtime_envelope_summary(&non_loopback).is_err());
        let mut claimed_publisher = envelope.clone();
        claimed_publisher["observed_runtime"]["identity"]["artifact_publisher"] =
            Value::String("unverified-publisher".to_string());
        assert!(observed_runtime_envelope_summary(&claimed_publisher).is_err());
        let mut claimed_quant = envelope.clone();
        claimed_quant["observed_runtime"]["claim_boundary"]["quantization"] =
            Value::String("verified".to_string());
        assert!(observed_runtime_envelope_summary(&claimed_quant).is_err());
        let mut relative_path = envelope.clone();
        relative_path["observed_runtime"]["identity"]["reported_model_id"] =
            Value::String("models/private.gguf".to_string());
        relative_path["observed_runtime"]["identity"]["reported_model_ids"] =
            json!(["models/private.gguf"]);
        assert!(observed_runtime_envelope_summary(&relative_path).is_err());
        let mut credential_label = envelope.clone();
        credential_label["observed_runtime"]["identity"]["reported_model_id"] =
            Value::String("user:password@host".to_string());
        credential_label["observed_runtime"]["identity"]["reported_model_ids"] =
            json!(["user:password@host"]);
        assert!(observed_runtime_envelope_summary(&credential_label).is_err());
        let mut headline_claim = envelope.clone();
        headline_claim["evidence_boundary"]["headline_capability_eligible"] = Value::Bool(true);
        assert!(observed_runtime_envelope_summary(&headline_claim).is_err());
        assert!(observed_runtime_envelope_summary(&json!({
            "contract_version": "observed_quick_suite_v1",
            "suite": {"suite_id": "observed_quick_suite_v1", "tier": "standard"}
        }))
        .is_err());
    }

    #[test]
    fn observed_sidecar_output_is_bounded() {
        let mut output = Vec::new();
        assert!(append_observed_output(
            &mut output,
            &vec![0_u8; OBSERVED_RUNTIME_MAX_CAPTURED_OUTPUT_BYTES],
            "standard"
        )
        .is_ok());
        assert!(append_observed_output(&mut output, &[0_u8], "standard").is_err());
    }

    #[test]
    fn pairing_mutation_waits_for_an_observed_upload_guard() {
        // Tests that take the pairing lock run one after another.
        with_a_pairing_of_its_own(|| async {
            let observed_guard = PAIRING_STATE_LOCK.read().await;
            let mut pairing_change = tokio::spawn(async {
                let _pairing_guard = PAIRING_STATE_LOCK.write().await;
                true
            });
            assert!(
                tokio::time::timeout(Duration::from_millis(20), &mut pairing_change)
                    .await
                    .is_err()
            );
            drop(observed_guard);
            assert!(tokio::time::timeout(Duration::from_secs(1), pairing_change)
                .await
                .expect("pairing mutation should resume")
                .expect("pairing task"));
        });
    }

    #[test]
    fn observed_sidecar_exit_code_must_match_the_reported_suite_status() {
        assert!(observed_exit_matches_suite(Some(0), Some("completed")));
        assert!(observed_exit_matches_suite(Some(1), Some("failed")));
        assert!(observed_exit_matches_suite(Some(1), Some("partial")));
        assert!(!observed_exit_matches_suite(Some(0), Some("failed")));
        assert!(!observed_exit_matches_suite(Some(1), Some("completed")));
        assert!(!observed_exit_matches_suite(Some(2), Some("failed")));
        assert!(!observed_exit_matches_suite(None, Some("completed")));
    }

    #[test]
    fn observed_upload_receipt_requires_the_expected_completed_intake() {
        let receipt = observed_upload_receipt(
            "observed_123",
            200,
            &json!({
                "observed_run": {
                    "observed_run_id": "observed_123",
                    "status": "completed"
                },
                "idempotency": {"replayed": true}
            }),
        )
        .expect("valid receipt");
        assert_eq!(receipt["status"], "uploaded");
        assert_eq!(receipt["replayed"], true);
        assert!(observed_upload_receipt(
            "observed_123",
            200,
            &json!({
                "observed_run": {
                    "observed_run_id": "observed_other",
                    "status": "completed"
                },
                "idempotency": {"replayed": false}
            }),
        )
        .is_err());
        assert!(observed_upload_receipt(
            "observed_123",
            200,
            &json!({
                "observed_run": {
                    "observed_run_id": "observed_123",
                    "status": "pending"
                },
                "idempotency": {"replayed": false}
            }),
        )
        .is_err());
    }

    #[test]
    fn observed_upload_errors_keep_safe_actionable_classes() {
        assert!(observed_upload_error_message("HTTP 410").contains("expired"));
        assert!(observed_upload_error_message("HTTP 409").contains("different result"));
        assert!(observed_upload_error_message("HTTP 401").contains("Pair"));
        assert!(!observed_upload_error_message("secret detail").contains("secret"));
    }

    #[test]
    fn observed_failure_callbacks_use_bounded_codes_and_receipts() {
        assert_eq!(
            observed_failure_reason_code("The observed check exceeded its 10-minute safety limit."),
            "runner_timeout"
        );
        assert_eq!(
            observed_failure_reason_code("Runner pairing changed during the observed check."),
            "pairing_changed"
        );
        assert_eq!(
            observed_failure_reason_code("private unexpected detail"),
            "observed_check_failed"
        );
        let receipt = json!({
            "observed_run": {
                "observed_run_id": "observed_123",
                "status": "failed",
                "failure_reason_code": "runner_timeout"
            },
            "idempotency": {"replayed": false}
        });
        assert!(
            validate_observed_failure_receipt(&receipt, "observed_123", "runner_timeout").is_ok()
        );
        assert!(
            validate_observed_failure_receipt(&receipt, "observed_other", "runner_timeout")
                .is_err()
        );
    }

    #[test]
    fn hub_handoff_summary_marks_only_terminal_run_states_terminal() {
        for status in ["completed", "failed", "cancelled"] {
            let summary = hub_run_handoff_summary(
                "run_terminal",
                &json!({
                    "run": {"status": status}
                }),
            );
            assert_eq!(summary["run_id"], "run_terminal");
            assert_eq!(summary["status"], status);
            assert_eq!(summary["terminal"], true);
        }

        let queued = hub_run_handoff_summary(
            "run_queued",
            &json!({
                "run": {
                    "status": "awaiting_execution",
                    "run_config_id": "rcfg_queued",
                    "execution_mode": "local_native",
                    "model": "Qwen/Qwen3.5-4B",
                    "backend_engine": "llama.cpp",
                    "worker": null
                }
            }),
        );
        assert_eq!(queued["terminal"], false);
        assert_eq!(queued["run_config_id"], "rcfg_queued");
        assert_eq!(queued["execution_mode"], "local_native");
        assert_eq!(queued["model"], "Qwen/Qwen3.5-4B");
        assert_eq!(queued["backend"], "llama.cpp");
        assert!(queued["claim_boundary"]
            .as_str()
            .unwrap_or("")
            .contains("after claim and before benchmark scoring"));

        let resumed = hub_run_resume_summary(
            "run_requeued",
            &json!({"run": {"status": "awaiting_execution"}}),
        );
        assert_eq!(resumed["resume_requested"], true);
        assert_eq!(resumed["status"], "awaiting_execution");
        assert_eq!(resumed["terminal"], false);
    }
}
