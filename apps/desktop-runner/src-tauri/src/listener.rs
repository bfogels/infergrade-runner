//! Supervise the Desktop sidecar for Hub-assigned work.
//!
//! The Python worker owns job claims, execution, and uploads. This module
//! supplies the paired profile and credentials, forwards redacted events to
//! the window, and keeps the process under supervision until it exits.

use crate::{
    background, hf_credentials, index_jobs::IndexJobs, load_runner_profile,
    load_runner_token_value, pairing_held_still, runner_config_dir, runner_token_available,
    shown_profile, SIDECAR_BINARY_NAME,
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
/// How long a stop may take. An index job ends its benchmark's tools and its model server first, and goes back to the queue.
const STOP_WITHIN: Duration = Duration::from_secs(30);
const STOP_AN_INDEX_JOB_WITHIN: Duration = Duration::from_secs(90);
const STOP_LOOK: Duration = Duration::from_millis(100);

/// Hold the child and work guard until the matching termination event.
/// A pending stop also blocks new starts while the request is in flight.
#[derive(Default)]
pub(crate) struct ListenerProcess {
    child: Mutex<Option<CommandChild>>,
    work: Mutex<Option<background::WorkGuard>>,
    stopping: Mutex<Option<u32>>,
    told: Mutex<ListenerTold>,
    pub(crate) index: Mutex<IndexJobs>,
}

/// What a page needs to know of the live listener when it loads again, which
/// the window can do while a benchmark runs.
#[derive(Clone, Default)]
struct ListenerTold {
    /// The saved connection that the listener began with. Another program can
    /// save a different one since.
    connection: Option<Value>,
    /// Its last word about its contact with Hub and its last word about its
    /// work, in the order it said them. It says neither again by itself.
    last_words: Vec<Value>,
}

/// The two subjects that a listener's last words are kept for.
#[derive(PartialEq)]
enum Subject {
    Contact,
    Work,
}

/// The page reads the same lines: hubContactFromLine in desktopHelpers.js.
fn subject_of(payload: &Value) -> Option<Subject> {
    match payload["type"].as_str()? {
        "assignment_update" | "assignment_idle" => Some(Subject::Work),
        "stdout" | "stderr" => {
            let line = payload["line"].as_str()?;
            // Where the computer's own text encoding has no ✓, as on Windows,
            // Python writes something else in its place.
            let marked = line
                .split_once(' ')
                .filter(|(mark, _)| mark.chars().count() <= 6)
                .is_some_and(|(_, words)| {
                    words.starts_with("Runner connected")
                        || words.starts_with("Hub connection restored.")
                });
            (marked || line.starts_with("Hub connection interrupted: ")).then_some(Subject::Contact)
        }
        _ => None,
    }
}

impl ListenerTold {
    fn hear(&mut self, payload: &Value, now_ms: u64) {
        let Some(subject) = subject_of(payload) else {
            return;
        };
        let earlier = self
            .last_words
            .iter()
            .position(|words| subject_of(words).as_ref() == Some(&subject))
            .map(|place| self.last_words.remove(place));
        self.last_words.push(if subject == Subject::Work {
            assignment_to_keep(earlier.as_ref(), payload, now_ms)
        } else {
            payload.clone()
        });
    }
}

/// Keeps when this listener first spoke of the run, so that a new page does not
/// count its time from zero, and that the run ended while its result was being
/// sent. Hub may have the result then.
fn assignment_to_keep(last: Option<&Value>, payload: &Value, now_ms: u64) -> Value {
    let last =
        last.filter(|last| last["run_id"].is_string() && last["run_id"] == payload["run_id"]);
    let first_seen = last
        .and_then(|last| last["first_seen_ms"].as_u64())
        .unwrap_or(now_ms);
    let mut kept = payload.clone();
    kept["first_seen_ms"] = json!(first_seen);
    if last.is_some_and(|last| last["phase"] == "Uploading") && kept["phase"] != "Uploading" {
        kept["while_sending"] = json!(true);
    }
    kept
}

/// A listener that is alive has a process id. Without one there is nothing to tell.
fn listener_status(pid: Option<u32>, stopping: Option<u32>, told: &ListenerTold) -> Value {
    match pid {
        Some(_) => json!({
            "pid": pid,
            "stopping": stopping == pid,
            "connection": told.connection,
            "last_words": told.last_words,
        }),
        None => json!({"pid": null}),
    }
}

impl ListenerProcess {
    /// Whether a listener runs, and whether it is being stopped.
    pub(crate) fn alive(&self) -> Result<(bool, bool), String> {
        let child = self
            .child
            .lock()
            .map_err(|_| "listener state is unavailable".to_string())?;
        let status = self.status(&child)?;
        Ok((!status["pid"].is_null(), status["stopping"] == true))
    }

    fn stop_within(&self) -> Duration {
        if self.index.lock().is_ok_and(|index| index.running()) {
            STOP_AN_INDEX_JOB_WITHIN
        } else {
            STOP_WITHIN
        }
    }

    fn status(&self, child: &Option<CommandChild>) -> Result<Value, String> {
        let unavailable = || "listener state is unavailable".to_string();
        let stopping = *self.stopping.lock().map_err(|_| unavailable())?;
        let told = self.told.lock().map_err(|_| unavailable())?;
        Ok(listener_status(
            child.as_ref().map(CommandChild::pid),
            stopping,
            &told,
        ))
    }
}

/// The worker writes its events to standard error, beside its ordinary lines,
/// so both streams are heard and passed on in the same way.
fn hear_listener(
    told: &Mutex<ListenerTold>,
    stream_type: &str,
    text: &str,
    pid: u32,
    now_ms: u64,
    sensitive_values: &[String],
) -> Vec<Value> {
    let mut events = listener_events_from_output(stream_type, text, sensitive_values);
    for payload in &mut events {
        payload["listener_pid"] = json!(pid);
        if let Ok(mut told) = told.lock() {
            told.hear(payload, now_ms);
        }
    }
    events
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |now| now.as_millis() as u64)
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
    let profile = if typed_token_present {
        load_runner_profile()?
    } else {
        shown_profile()?
    };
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

/// What a listener starts with: its plan, its profile and its token. With the
/// saved pairing all three are the app's own, whoever wrote the saved profile.
/// A typed token goes where it is pointed. The saved one opens for its own Hub.
pub(crate) fn listener_connection(
    api_url: &str,
    typed_token: &str,
) -> Result<(Value, Option<Value>, Option<String>), String> {
    // Released on return, before the listener is started.
    let _pairing_guard = pairing_held_still()?;
    let saved = load_runner_profile()?;
    let typed_token_present = !typed_token.is_empty();
    let (profile, stored_token) = if typed_token_present {
        (saved, None)
    } else {
        let token = load_runner_token_value()?;
        let profile = token.as_ref().map(|token| token.profile(saved.as_ref()));
        (profile, token)
    };
    let plan = build_listener_start_plan(
        api_url,
        typed_token_present,
        profile.as_ref(),
        stored_token.is_some() || typed_token_present && runner_token_available()?,
    )?;
    let token = if typed_token_present {
        Some(typed_token.to_string())
    } else {
        stored_token
            .map(|token| token.for_hub(api_url).map(str::to_string))
            .transpose()
            .map_err(|error| error.message().to_string())?
    };
    if plan["can_start"] != true {
        return Err("Pair this machine before starting the local Runner listener.".to_string());
    }
    Ok((plan, profile, token))
}

#[tauri::command]
pub(crate) fn start_runner_listener(
    app: AppHandle,
    state: State<ListenerProcess>,
    api_url: String,
    typed_token: Option<String>,
) -> Result<Value, String> {
    let mut work_guard = background::WorkGuard::begin()?;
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
    let (plan, profile, token_for_child) = listener_connection(&api_url, &typed_token)?;
    let normalized_api_url = plan
        .get("api_url")
        .and_then(Value::as_str)
        .ok_or_else(|| "listener start plan did not include a Hub API URL".to_string())?
        .to_string();
    let (hf_token, hf_warning) = hf_credentials::listener_token();
    let mut sensitive_values = token_for_child
        .as_ref()
        .map(|token| vec![token.clone()])
        .unwrap_or_default();

    if let Some(token) = hf_credentials::inherited_token().or_else(|| hf_token.clone()) {
        sensitive_values.push(token);
    }
    let runner_id = (plan["credential_source"] == "saved_pairing")
        .then(|| plan["runner_id"].as_str())
        .flatten();
    let (index_words, index_jobs) = IndexJobs::for_listener(runner_id);
    let mut command = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|error| format!("could not prepare Runner sidecar: {error}"))?
        .args(listener_start_arguments(&plan, &normalized_api_url)?)
        .args(index_words)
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
    let connection = profile
        .as_ref()
        .map(|saved| json!({"runner_id": saved["runner_id"], "api_url": saved["api_url"]}));
    if let Ok(mut told) = state.told.lock() {
        *told = ListenerTold {
            connection: connection.clone(),
            last_words: Vec::new(),
        };
    }
    if let Ok(mut index) = state.index.lock() {
        *index = index_jobs;
    }
    work_guard.done_by(pid);
    *child_slot = Some(child);
    *work_slot = Some(work_guard);
    drop(work_slot);
    drop(child_slot);

    let event_app = app.clone();
    tauri::async_runtime::spawn(async move {
        let pass_on = |stream_type: &str, bytes: &[u8]| {
            if let Ok(mut index) = event_app.state::<ListenerProcess>().index.lock() {
                index.hear(&String::from_utf8_lossy(bytes));
            }
            let heard = hear_listener(
                &event_app.state::<ListenerProcess>().told,
                stream_type,
                &String::from_utf8_lossy(bytes),
                pid,
                now_ms(),
                &sensitive_values,
            );
            for payload in heard {
                emit_listener_event(&event_app, payload);
            }
        };
        while let Some(event) = events.recv().await {
            match event {
                CommandEvent::Stdout(bytes) => pass_on("stdout", &bytes),
                CommandEvent::Stderr(bytes) => pass_on("stderr", &bytes),
                CommandEvent::Error(error) => emit_listener_event(
                    &event_app,
                    json!({"type": "error", "listener_pid":pid, "detail": redact_listener_text(&error, &sensitive_values)}),
                ),
                CommandEvent::Terminated(payload) => {
                    let listener_state = event_app.state::<ListenerProcess>();
                    if let Ok(mut child) = listener_state.child.lock() {
                        if child.as_ref().is_some_and(|child| child.pid() == pid) {
                            *child = None;
                            if let Ok(mut index) = listener_state.index.lock() {
                                index.ended();
                            }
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
        "connection": connection,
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
    for _ in 0..state.stop_within().as_millis() / STOP_LOOK.as_millis() {
        let stopped = state
            .child
            .lock()
            .map_err(|_| "listener state is unavailable".to_string())?
            .as_ref()
            .is_none_or(|child| child.pid() != pid);
        if stopped {
            return Ok(json!({"status":"stopped","pid":pid}));
        }
        tokio::time::sleep(STOP_LOOK).await;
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
    background::asked_to_stop(pid);
    Ok(json!({"status":"stop_requested","pid":pid}))
}

#[cfg(test)]
mod tests {
    use super::{
        assignment_to_keep, build_listener_start_plan, desktop_assignment_event_from_line,
        hear_listener, listener_events_from_output, listener_start_arguments, listener_status,
        redact_listener_text, subject_of, ListenerProcess, ListenerTold, Subject,
        STOP_AN_INDEX_JOB_WITHIN, STOP_WITHIN,
    };
    use serde_json::json;
    use std::sync::Mutex;

    /// The last words that are kept after the worker has written this.
    fn told_after(stream_type: &str, output: &str) -> ListenerTold {
        let told = Mutex::new(ListenerTold::default());
        hear_listener(&told, stream_type, output, 42, 1_000, &["secret".into()]);
        told.into_inner().unwrap()
    }

    #[test]
    fn a_page_that_loads_again_learns_what_the_live_listener_said_on_either_stream() {
        // The worker writes everything to standard error.
        let output = include_str!(
            "../../../../python/runner-core/tests/fixtures/desktop_listener_events.txt"
        );
        for stream_type in ["stderr", "stdout"] {
            let told = told_after(stream_type, output);
            let status = listener_status(Some(42), None, &told);
            assert_eq!(status["pid"], 42);
            assert_eq!(status["stopping"], false);
            let words = status["last_words"].as_array().unwrap();
            assert_eq!(words.len(), 1);
            assert_eq!(words[0]["phase"], "Complete");
            assert_eq!(words[0]["listener_pid"], 42);
            assert_eq!(words[0]["first_seen_ms"], 1_000);
        }
        // What is kept is redacted like what is passed on.
        let told = told_after(
            "stderr",
            "Hub connection interrupted: secret refused. Retrying quietly.\n",
        );
        assert!(!told.last_words[0].to_string().contains("secret"));
    }

    #[test]
    fn a_listener_without_an_index_job_is_waited_for_as_before() {
        let process = ListenerProcess::default();
        assert_eq!(process.alive().unwrap(), (false, false));
        assert_eq!(process.stop_within(), STOP_WITHIN);
        process
            .index
            .lock()
            .unwrap()
            .hear_line("job xjob-1: capability-index, tier Standard, model m");
        assert_eq!(process.stop_within(), STOP_AN_INDEX_JOB_WITHIN);
    }

    #[test]
    fn the_last_word_about_hub_and_about_work_keep_their_order() {
        let idle = "INFERGRADE_DESKTOP_EVENT {\"type\": \"assignment_idle\"}";
        let connected = "✓ Runner connected · waiting for benchmarks from Hub.";
        let lost = "Hub connection interrupted: <urlopen error timed out>. Retrying quietly.";
        let back = "✓ Hub connection restored.";
        let kept = |lines: &[&str]| -> Vec<String> {
            told_after("stderr", &lines.join("\n"))
                .last_words
                .iter()
                .map(|words| {
                    words["line"]
                        .as_str()
                        .or(words["type"].as_str())
                        .unwrap()
                        .to_string()
                })
                .collect()
        };
        assert_eq!(kept(&[connected]), [connected]);
        assert_eq!(kept(&[connected, idle]), [connected, "assignment_idle"]);
        assert_eq!(kept(&[connected, idle, lost]), ["assignment_idle", lost]);
        assert_eq!(kept(&[idle, lost, back, idle]), [back, "assignment_idle"]);
        // Windows writes the ✓ in its own way.
        let windows = "\\u2713 Runner connected \u{fffd} waiting for benchmarks from Hub.";
        assert_eq!(kept(&[lost, idle, windows]), ["assignment_idle", windows]);
        assert_eq!(kept(&["Another Runner connected"]), Vec::<String>::new());
        // Other lines and events say nothing about either.
        let paused = "INFERGRADE_DESKTOP_EVENT {\"type\": \"admission_status\", \"paused\": true}";
        assert_eq!(kept(&["Claimed run run_1.", paused]), Vec::<String>::new());
    }

    #[test]
    fn the_worker_still_says_what_is_listened_for() {
        let worker =
            include_str!("../../../../python/runner-core/src/infergrade/worker/listener.py");
        for start in [
            "✓ Runner connected",
            "✓ Hub connection restored.",
            "Hub connection interrupted: ",
        ] {
            assert!(
                worker.contains(&format!("emit_progress(\"{start}")),
                "{start}"
            );
            assert!(
                subject_of(&json!({"type": "stderr", "line": start})) == Some(Subject::Contact)
            );
        }
    }

    #[test]
    fn a_status_names_the_stop_and_the_connection_of_the_live_listener_only() {
        let connection = json!({"runner_id": "runner_1", "api_url": "https://hub.test/"});
        let told = ListenerTold {
            connection: Some(connection.clone()),
            last_words: vec![],
        };
        let live = listener_status(Some(42), Some(42), &told);
        assert_eq!(live["stopping"], true);
        assert_eq!(live["connection"], connection);
        // A stop of an earlier listener is not one of this one.
        assert_eq!(
            listener_status(Some(42), Some(41), &told)["stopping"],
            false
        );
        assert_eq!(listener_status(None, None, &told), json!({"pid": null}));
    }

    #[test]
    fn the_time_of_a_run_counts_from_the_first_word_about_it() {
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
    }

    #[test]
    fn a_run_that_ended_while_its_result_was_being_sent_is_remembered_as_one() {
        let word = |run: &str, phase: &str| json!({"run_id": run, "phase": phase});
        let sending = assignment_to_keep(None, &word("run_a", "Uploading"), 1_000);
        let after = |payload| assignment_to_keep(Some(&sending), &payload, 2_000);
        let ended = after(word("run_a", "Needs attention"));
        assert_eq!(ended["while_sending"], true);
        for other in [
            after(word("run_a", "Uploading")),
            after(word("run_b", "Needs attention")),
            // A later try of the same run speaks for itself.
            assignment_to_keep(Some(&ended), &word("run_a", "Needs attention"), 3_000),
        ] {
            assert!(other["while_sending"].is_null());
        }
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
