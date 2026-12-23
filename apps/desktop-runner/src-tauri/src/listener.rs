//! Supervise the Desktop sidecar for Hub-assigned work.
//!
//! The Python worker owns job claims, execution, and uploads. This module
//! supplies the paired profile and credentials, forwards redacted events to
//! the window, and keeps the process under supervision until it exits.

use crate::{
    background, hf_credentials, load_runner_profile, load_runner_token_value, runner_config_dir,
    runner_token_available, SIDECAR_BINARY_NAME,
};
use infergrade_runner_engine::{build_listener_start_plan, redact_listener_text};
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};

const DESKTOP_EVENT_PREFIX: &str = "INFERGRADE_DESKTOP_EVENT ";

/// Hold the child and work guard until the matching termination event.
/// A pending stop also blocks new starts while the request is in flight.
#[derive(Default)]
pub(crate) struct ListenerProcess {
    child: Mutex<Option<CommandChild>>,
    work: Mutex<Option<background::WorkGuard>>,
    stopping: Mutex<Option<u32>>,
    /// What the live listener said last about its work. The window can load its
    /// page again while a benchmark runs, and the new page starts from this.
    last_assignment: Mutex<Option<Value>>,
}

fn is_assignment_event(payload: &Value) -> bool {
    matches!(
        payload["type"].as_str(),
        Some("assignment_update" | "assignment_idle")
    )
}

/// Keeps when this listener first spoke of the run, so that a new page does not
/// count its time from zero.
fn assignment_to_keep(last: Option<&Value>, payload: &Value, now_ms: u64) -> Value {
    let first_seen = last
        .filter(|last| last["run_id"].is_string() && last["run_id"] == payload["run_id"])
        .and_then(|last| last["first_seen_ms"].as_u64())
        .unwrap_or(now_ms);
    let mut kept = payload.clone();
    kept["first_seen_ms"] = json!(first_seen);
    kept
}

/// A listener that is alive has a process id. Without one there is nothing to tell.
fn listener_status(pid: Option<u32>, last_assignment: Option<Value>) -> Value {
    json!({"pid": pid, "last_assignment": pid.and(last_assignment)})
}

impl ListenerProcess {
    fn status(&self, child: &Option<CommandChild>) -> Result<Value, String> {
        let last = self
            .last_assignment
            .lock()
            .map_err(|_| "listener state is unavailable".to_string())?;
        Ok(listener_status(
            child.as_ref().map(CommandChild::pid),
            last.clone(),
        ))
    }
}

/// Reads only. It starts nothing and touches no saved credential.
#[tauri::command]
pub(crate) fn runner_listener_status(state: State<ListenerProcess>) -> Result<Value, String> {
    let child = state
        .child
        .lock()
        .map_err(|_| "listener state is unavailable".to_string())?;
    state.status(&child)
}

#[tauri::command]
pub(crate) fn listener_start_plan(
    api_url: String,
    typed_token_present: bool,
) -> Result<Value, String> {
    let profile = load_runner_profile()?;
    let token_available = runner_token_available()?;
    build_listener_start_plan(
        &api_url,
        typed_token_present,
        profile.as_ref(),
        token_available,
    )
}

fn emit_listener_event(app: &AppHandle, payload: Value) {
    let _ = app.emit("runner-listener-event", payload);
}

fn redact_listener_event_value(value: Value, sensitive_values: &[String]) -> Value {
    match value {
        Value::String(text) => Value::String(redact_listener_text(&text, sensitive_values)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_listener_event_value(item, sensitive_values))
                .collect(),
        ),
        Value::Object(map) => Value::Object(
            map.into_iter()
                .map(|(key, item)| (key, redact_listener_event_value(item, sensitive_values)))
                .collect(),
        ),
        other => other,
    }
}

fn desktop_assignment_event_from_line(line: &str, sensitive_values: &[String]) -> Option<Value> {
    let payload = line.strip_prefix(DESKTOP_EVENT_PREFIX)?;
    serde_json::from_str::<Value>(payload)
        .ok()
        .map(|value| redact_listener_event_value(value, sensitive_values))
}

/// The worker can mix prefixed JSON events and ordinary log lines on either
/// stream. Redact both before passing them to the browser.
fn listener_events_from_output(
    stream_type: &str,
    text: &str,
    sensitive_values: &[String],
) -> Vec<Value> {
    text.lines()
        .filter_map(|line| {
            let trimmed = line.trim_end();
            if trimmed.is_empty() {
                return None;
            }
            Some(desktop_assignment_event_from_line(trimmed, sensitive_values).unwrap_or_else(|| {
                json!({"type": stream_type, "line": redact_listener_text(trimmed, sensitive_values)})
            }))
        })
        .collect()
}

fn listener_start_arguments(plan: &Value, api_url: &str) -> Result<Vec<String>, String> {
    let mut args = vec![
        "start".to_string(),
        "--api-url".to_string(),
        api_url.to_string(),
    ];
    if plan["credential_source"] == "saved_pairing" {
        for (flag, field) in [
            ("--worker-id", "runner_id"),
            ("--execution-mode", "execution_mode"),
        ] {
            let value = plan[field]
                .as_str()
                .filter(|value| !value.trim().is_empty())
                .ok_or_else(|| {
                    format!("Saved pairing is missing {field}. Pair this Runner again.")
                })?;
            args.extend([flag.to_string(), value.to_string()]);
        }
    }
    Ok(args)
}

#[tauri::command]
pub(crate) fn start_runner_listener(
    app: AppHandle,
    state: State<ListenerProcess>,
    api_url: String,
    typed_token: Option<String>,
) -> Result<Value, String> {
    let work_guard = background::WorkGuard::begin()?;
    let mut child_slot = state
        .child
        .lock()
        .map_err(|_| "listener state is unavailable".to_string())?;
    if child_slot.is_some() {
        let mut running = state.status(&child_slot)?;
        running["status"] = json!("already_running");
        return Ok(running);
    }

    if state
        .stopping
        .lock()
        .map_err(|_| "listener stop state is unavailable".to_string())?
        .is_some()
    {
        return Err("Runner is still finishing its stop request. Try again in a moment.".into());
    }
    let mut work_slot = state
        .work
        .lock()
        .map_err(|_| "listener lifecycle is unavailable".to_string())?;
    let typed_token = typed_token.unwrap_or_default().trim().to_string();
    let typed_token_present = !typed_token.is_empty();
    let profile = load_runner_profile()?;
    let stored_token = load_runner_token_value()?;
    let plan = build_listener_start_plan(
        &api_url,
        typed_token_present,
        profile.as_ref(),
        stored_token.is_some(),
    )?;
    if plan["can_start"] != true {
        return Err("Pair this machine before starting the local Runner listener.".to_string());
    }
    let normalized_api_url = plan
        .get("api_url")
        .and_then(Value::as_str)
        .ok_or_else(|| "listener start plan did not include a Hub API URL".to_string())?
        .to_string();
    let token_for_child = if typed_token_present {
        Some(typed_token)
    } else {
        stored_token
    };
    let (hf_token, hf_warning) = hf_credentials::listener_token();
    let mut sensitive_values = token_for_child
        .as_ref()
        .map(|token| vec![token.clone()])
        .unwrap_or_default();

    if let Some(token) = hf_credentials::inherited_token().or_else(|| hf_token.clone()) {
        sensitive_values.push(token);
    }
    let mut command = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|error| format!("could not prepare Runner sidecar: {error}"))?
        .args(listener_start_arguments(&plan, &normalized_api_url)?)
        // Python must read the same pairing profile as this supervisor, including
        // Windows APPDATA rather than Python's default ~/.config directory.
        .env("INFERGRADE_CONFIG_DIR", runner_config_dir()?)
        .env("INFERGRADE_DESKTOP_EVENTS", "1");
    if let Some(token) = token_for_child {
        command = command.env("INFERGRADE_HUB_TOKEN", token);
    }
    if let Some(token) = hf_token {
        command = command.env("HF_TOKEN", token);
    }
    let (mut events, child) = command
        .spawn()
        .map_err(|error| format!("could not start Runner listener: {error}"))?;
    let pid = child.pid();
    if let Ok(mut last) = state.last_assignment.lock() {
        *last = None;
    }
    *child_slot = Some(child);
    *work_slot = Some(work_guard);
    drop(work_slot);
    drop(child_slot);

    let event_app = app.clone();
    tauri::async_runtime::spawn(async move {
        while let Some(event) = events.recv().await {
            match event {
                CommandEvent::Stdout(bytes) => {
                    let line = String::from_utf8_lossy(&bytes);
                    for mut payload in
                        listener_events_from_output("stdout", &line, &sensitive_values)
                    {
                        payload["listener_pid"] = json!(pid);
                        if is_assignment_event(&payload) {
                            let listener_state = event_app.state::<ListenerProcess>();
                            if let Ok(mut last) = listener_state.last_assignment.lock() {
                                let now_ms = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map_or(0, |now| now.as_millis() as u64);
                                *last = Some(assignment_to_keep(last.as_ref(), &payload, now_ms));
                            };
                        }
                        emit_listener_event(&event_app, payload);
                    }
                }
                CommandEvent::Stderr(bytes) => {
                    let line = String::from_utf8_lossy(&bytes);
                    for mut payload in
                        listener_events_from_output("stderr", &line, &sensitive_values)
                    {
                        payload["listener_pid"] = json!(pid);
                        emit_listener_event(&event_app, payload);
                    }
                }
                CommandEvent::Error(error) => emit_listener_event(
                    &event_app,
                    json!({"type": "error", "listener_pid":pid, "detail": redact_listener_text(&error, &sensitive_values)}),
                ),
                CommandEvent::Terminated(payload) => {
                    let listener_state = event_app.state::<ListenerProcess>();
                    if let Ok(mut child) = listener_state.child.lock() {
                        if child.as_ref().is_some_and(|child| child.pid() == pid) {
                            *child = None;
                            if let Ok(mut work) = listener_state.work.lock() {
                                *work = None;
                            }
                        }
                    }
                    emit_listener_event(
                        &event_app,
                        json!({"type": "terminated", "listener_pid":pid, "code": payload.code}),
                    );
                    break;
                }
                _ => {}
            }
        }
    });

    Ok(json!({
        "status": "started",
        "pid": pid,
        "plan": plan,
        "credential_warning": if hf_warning { Some("The optional Hugging Face credential could not be read. Public and cached models can still run; check Hugging Face Settings for gated downloads.") } else { None },
    }))
}

#[tauri::command]
pub(crate) async fn stop_runner_listener(
    state: State<'_, ListenerProcess>,
) -> Result<Value, String> {
    let _work_guard = background::WorkGuard::begin()?;
    let pid = {
        let child = state
            .child
            .lock()
            .map_err(|_| "listener state is unavailable".to_string())?;
        let pid = match child.as_ref() {
            Some(child) => child.pid(),
            None => return Ok(json!({"status":"not_running"})),
        };
        let mut stopping = state
            .stopping
            .lock()
            .map_err(|_| "listener stop state is unavailable".to_string())?;
        if stopping.is_some() {
            return Err("A listener stop request is already in progress.".into());
        }
        *stopping = Some(pid);
        pid
    };
    struct StopFence<'a> {
        slot: &'a Mutex<Option<u32>>,
        pid: u32,
    }
    impl Drop for StopFence<'_> {
        fn drop(&mut self) {
            if let Ok(mut slot) = self.slot.lock() {
                if *slot == Some(self.pid) {
                    *slot = None;
                }
            }
        }
    }
    let _fence = StopFence {
        slot: &state.stopping,
        pid,
    };
    request_listener_stop(&state, pid)?;
    for _ in 0..300 {
        let stopped = state
            .child
            .lock()
            .map_err(|_| "listener state is unavailable".to_string())?
            .as_ref()
            .is_none_or(|child| child.pid() != pid);
        if stopped {
            return Ok(json!({"status":"stopped","pid":pid}));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Err("Runner has not confirmed that listening stopped. Keep it open and check Activity.".into())
}

fn request_listener_stop(state: &ListenerProcess, expected_pid: u32) -> Result<Value, String> {
    let child = state
        .child
        .lock()
        .map_err(|_| "listener state is unavailable".to_string())?;
    let Some(child) = child.as_ref() else {
        return Ok(json!({"status":"not_running"}));
    };
    let pid = child.pid();
    if pid != expected_pid {
        return Err(
            "Listener changed before the stop request. No other listener was interrupted.".into(),
        );
    }
    #[cfg(unix)]
    {
        // The long-running sidecar execs Python in place. SIGINT lets its
        // KeyboardInterrupt/finally paths stop model servers and report failure.
        if unsafe { libc::kill(pid as libc::pid_t, libc::SIGINT) } != 0 {
            return Err("Could not request listener interruption. Runner remains open.".into());
        }
    }
    #[cfg(windows)]
    {
        // The sidecar owns a kill-on-close Windows job; /T also covers the
        // development fallback. Retain supervision until Terminated is observed.
        let status = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .map_err(|_| {
                "Could not request listener interruption. Runner remains open.".to_string()
            })?;
        if !status.success() {
            return Err("Could not request listener interruption. Runner remains open.".into());
        }
    }
    Ok(json!({"status":"stop_requested","pid":pid}))
}

#[cfg(test)]
mod tests {
    use super::{
        assignment_to_keep, build_listener_start_plan, desktop_assignment_event_from_line,
        is_assignment_event, listener_events_from_output, listener_start_arguments,
        listener_status, redact_listener_text,
    };
    use serde_json::json;

    #[test]
    fn a_page_that_loads_again_learns_what_the_live_listener_does() {
        let update = json!({"type": "assignment_update", "phase": "Running", "listener_pid": 42});
        assert!(is_assignment_event(&update));
        assert!(is_assignment_event(&json!({"type": "assignment_idle"})));
        for other in ["stdout", "stderr", "error", "terminated"] {
            assert!(!is_assignment_event(&json!({"type": other})));
        }
        assert_eq!(
            listener_status(Some(42), Some(update.clone())),
            json!({"pid": 42, "last_assignment": update})
        );
        // Its time counts from the first word about it, and that of the next run from its own.
        let first = assignment_to_keep(None, &json!({"run_id": "run_a", "progress": 5}), 1_000);
        let later = assignment_to_keep(Some(&first), &json!({"run_id": "run_a"}), 9_000);
        let next = assignment_to_keep(Some(&later), &json!({"run_id": "run_b"}), 12_000);
        let idle = assignment_to_keep(Some(&next), &json!({"type": "assignment_idle"}), 15_000);
        let idle_again =
            assignment_to_keep(Some(&idle), &json!({"type": "assignment_idle"}), 16_000);
        for (kept, expected) in [
            (&first, 1_000),
            (&later, 1_000),
            (&next, 12_000),
            (&idle, 15_000),
            (&idle_again, 16_000),
        ] {
            assert_eq!(kept["first_seen_ms"], json!(expected));
        }
        assert_eq!(first["progress"], json!(5));
        // What an earlier listener said does not outlive it.
        assert_eq!(
            listener_status(None, Some(update)),
            json!({"pid": null, "last_assignment": null})
        );
    }

    #[test]
    fn listener_arguments_bind_saved_pairing_without_exposing_token() {
        let plan = json!({"credential_source": "saved_pairing", "runner_id": "runner_paired",
                          "execution_mode": "local_native", "access_token": "secret-not-an-argument"});
        assert_eq!(
            listener_start_arguments(&plan, "https://api.infergrade.com").unwrap(),
            [
                "start",
                "--api-url",
                "https://api.infergrade.com",
                "--worker-id",
                "runner_paired",
                "--execution-mode",
                "local_native"
            ]
        );
        let typed = json!({"credential_source": "typed_input", "runner_id": "stale_profile",
                           "execution_mode": "local_container"});
        assert_eq!(
            listener_start_arguments(&typed, "https://api.infergrade.com").unwrap(),
            ["start", "--api-url", "https://api.infergrade.com"]
        );
        assert!(listener_start_arguments(
            &json!({"credential_source": "saved_pairing"}),
            "https://api.infergrade.com"
        )
        .is_err());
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
    fn listener_output_redacts_child_env_token_before_browser_event() {
        let redacted = redact_listener_text(
            "starting with qbhr_secret_token in stderr",
            &[String::from("qbhr_secret_token")],
        );

        assert_eq!(redacted, "starting with [redacted] in stderr");
        assert!(!redacted.contains("qbhr_secret_token"));
    }

    #[test]
    fn parses_structured_desktop_assignment_events_from_sidecar_output() {
        let event = desktop_assignment_event_from_line(
            r#"INFERGRADE_DESKTOP_EVENT {"type":"assignment_update","phase":"Running","run_id":"run_123","progress":42}"#,
            &[],
        )
        .expect("desktop event");

        assert_eq!(event["type"], "assignment_update");
        assert_eq!(event["phase"], "Running");
        assert_eq!(event["run_id"], "run_123");
        assert_eq!(event["progress"], 42);
        assert_eq!(
            desktop_assignment_event_from_line("regular stdout", &[]),
            None
        );
        assert_eq!(
            desktop_assignment_event_from_line("INFERGRADE_DESKTOP_EVENT not-json", &[]),
            None
        );
    }

    #[test]
    fn splits_listener_chunks_into_structured_and_redacted_events() {
        let events = listener_events_from_output(
            "stderr",
            "INFERGRADE_DESKTOP_EVENT {\"type\":\"assignment_update\",\"phase\":\"Preparing\",\"run_id\":\"run_123\",\"description\":\"using qbhr_secret\"}\nClaimed run run_123 with qbhr_secret.\nINFERGRADE_DESKTOP_EVENT {\"type\":\"assignment_update\",\"phase\":\"Running\",\"run_id\":\"run_123\",\"progress\":60,\"nested\":[\"qbhr_secret\"]}\n",
            &["qbhr_secret".to_string()],
        );

        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "assignment_update");
        assert_eq!(events[0]["phase"], "Preparing");
        assert_eq!(events[0]["description"], "using [redacted]");
        assert_eq!(events[1]["type"], "stderr");
        assert_eq!(events[1]["line"], "Claimed run run_123 with [redacted].");
        assert_eq!(events[2]["phase"], "Running");
        assert_eq!(events[2]["progress"], 60);
        assert_eq!(events[2]["nested"][0], "[redacted]");
    }

    #[test]
    fn parses_python_worker_assignment_lifecycle() {
        let output = include_str!(
            "../../../../python/runner-core/tests/fixtures/desktop_listener_events.txt"
        );
        let events = listener_events_from_output("stderr", output, &[]);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0]["type"], "assignment_idle");

        let preparing = &events[1];
        assert_eq!(preparing["type"], "assignment_update");
        assert_eq!(preparing["run_id"], "run_example");
        assert_eq!(preparing["phase"], "Preparing");
        assert_eq!(preparing["progress"], 16);
        assert_eq!(preparing["preflight"]["stage"], "non_executing");
        assert_eq!(preparing["preflight"]["status"], "passed");

        let complete = &events[2];
        assert_eq!(complete["type"], "assignment_update");
        assert_eq!(complete["run_id"], preparing["run_id"]);
        assert_eq!(complete["phase"], "Complete");
        assert_eq!(complete["progress"], 100);
        assert_eq!(complete["result_id"], "result_example");
    }
}
