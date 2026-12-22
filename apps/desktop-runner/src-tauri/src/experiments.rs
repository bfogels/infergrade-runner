//! Private experiments: write one setup, prepare one benchmark, or run the jobs that the paired Hub queued.
//!
//! Python owns every rule and every file. This module starts one fixed command at a time, gives the pairing
//! token to the worker alone, and keeps the process under supervision until it has really ended. No path,
//! token or model text goes to the window.
use crate::{
    background::WorkGuard,
    load_runner_profile, load_runner_token_value,
    private_benchmark::{child_environment, interrupt},
    runner_config_dir, SIDECAR_BINARY_NAME,
};
use infergrade_runner_engine::build_listener_start_plan;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;
use tauri::{async_runtime::Receiver, AppHandle, Manager, State};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};

const UNAVAILABLE: &str = "The state of private experiments is unavailable.";
const CHECK_BYTES: usize = 64 * 1024;

#[derive(Default)]
pub(crate) struct Experiments {
    process: Mutex<Process>,
}

#[derive(Default)]
struct Process {
    child: Option<CommandChild>,
    work: Option<WorkGuard>,
    shown: Value,
}

/// Everything that the window can ask for.
#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Action {
    Setup {
        name: String,
        model_path: String,
        context_tokens: u32,
        gpu_layers: u32,
        replace: bool,
    },
    Prepare {
        benchmark: String,
    },
    // The braces matter: without them, unknown fields would be ignored and not refused.
    Work {},
}

impl Action {
    fn name(&self) -> &'static str {
        match self {
            Action::Setup { .. } => "setup",
            Action::Prepare { .. } => "prepare",
            Action::Work {} => "work",
        }
    }
}

fn plain_name(name: &str) -> bool {
    name.len() <= 64
        && name.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || (index > 0 && b"._-".contains(&byte))
        })
        && !name.is_empty()
}

fn usable_path(path: &str) -> bool {
    path.len() <= 4096 && !path.chars().any(char::is_control) && Path::new(path).is_absolute()
}

fn arguments(
    action: &Action,
    setups: &str,
    runtime: &Value,
    api_url: &str,
) -> Result<Vec<String>, String> {
    let words = match action {
        Action::Setup {
            name,
            model_path,
            context_tokens,
            gpu_layers,
            replace,
        } => {
            if !plain_name(name) {
                return Err("Use up to 64 lowercase letters, digits, dots, dashes and underscores for the name.".into());
            }
            let server = runtime["selection"]["binaries"]["server"]
                .as_str()
                .filter(|path| usable_path(path))
                .ok_or("Install or select a llama.cpp runtime with a server first.")?;
            if !usable_path(model_path) {
                return Err("Choose a local GGUF file.".into());
            }
            let (context, layers) = (context_tokens.to_string(), gpu_layers.to_string());
            let mut words = vec![
                "experimental-setup",
                name,
                "--setups",
                setups,
                "--model-file",
                model_path,
                "--llama-server-path",
                server,
                "--context-tokens",
                &context,
                "--gpu-layers",
                &layers,
            ];
            if *replace {
                words.push("--replace");
            }
            return Ok(words.into_iter().map(String::from).collect());
        }
        Action::Prepare { benchmark } => {
            if !["aiperf", "evalscope"].contains(&benchmark.as_str()) {
                return Err("Choose a benchmark that this app carries.".into());
            }
            vec!["public-benchmark", "prepare", "--harness", benchmark]
        }
        Action::Work {} => vec![
            "experimental-worker",
            "--setups",
            setups,
            "--api-url",
            api_url,
        ],
    };
    Ok(words.into_iter().map(String::from).collect())
}

/// One of Runner's own short lines. Anything with a path, an address or unusual characters stays out.
fn shown_line(line: &str) -> Option<String> {
    let line = line.trim();
    if line.starts_with("job xjob-") {
        return Some("Running a job from the queue".into());
    }
    let line = line.strip_prefix("error: ").unwrap_or(line);
    (!line.is_empty()
        && line.len() <= 200
        && line
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b" .,:;'()_%-`".contains(&byte)))
    .then(|| line.to_string())
}

/// A stopped worker ends with 130, or with 0 if it had just finished.
fn ending(code: Option<i32>, stopping: bool) -> &'static str {
    match (code, stopping) {
        (Some(0), false) => "done",
        (Some(0) | Some(130), _) => "stopped",
        _ => "failed",
    }
}

fn environment() -> Result<Vec<(String, String)>, String> {
    let mut found = child_environment();
    // The worker and the listener see each other through one lock in this cache folder.
    for name in [
        "INFERGRADE_HARNESS_CACHE_DIR",
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "APPIMAGE",
    ] {
        if let Ok(value) = std::env::var(name) {
            found.push((name.into(), value));
        }
    }
    let config = runner_config_dir()?;
    let config = config
        .to_str()
        .ok_or("The settings folder has an unusual name.")?;
    found.push(("INFERGRADE_CONFIG_DIR".into(), config.into()));
    Ok(found)
}

fn setups_file() -> Result<String, String> {
    runner_config_dir()?
        .join("experimental-setups.json")
        .to_str()
        .map(String::from)
        .ok_or_else(|| "The settings folder has an unusual name.".into())
}

fn spawn(
    app: &AppHandle,
    words: Vec<String>,
    token: Option<String>,
) -> Result<(Receiver<CommandEvent>, CommandChild), String> {
    let mut command = app
        .shell()
        .sidecar(SIDECAR_BINARY_NAME)
        .map_err(|_| "Could not prepare the private experiment.")?
        .args(words)
        .env_clear()
        .envs(environment()?);
    if let Some(token) = token {
        command = command.env("INFERGRADE_HUB_TOKEN", token);
    }
    command
        .spawn()
        .map_err(|_| "Could not start the private experiment.".into())
}

#[tauri::command]
pub(crate) fn desktop_experiment_status(state: State<'_, Experiments>) -> Result<Value, String> {
    let process = state.process.lock().map_err(|_| UNAVAILABLE)?;
    Ok(if process.shown.is_null() {
        json!({"state": "idle"})
    } else {
        process.shown.clone()
    })
}

/// Names of the setups and benchmarks with null, or the reason why one cannot be used now. No network.
#[tauri::command]
pub(crate) async fn check_desktop_experiments(app: AppHandle) -> Result<Value, String> {
    let guard = WorkGuard::begin()?;
    let words = ["experimental-setup", "--check", "--setups", &setups_file()?].map(String::from);
    let (mut events, child) = spawn(&app, words.to_vec(), None)?;
    let checked = tokio::time::timeout(Duration::from_secs(120), async {
        let mut output = Vec::new();
        while let Some(event) = events.recv().await {
            match event {
                CommandEvent::Stdout(bytes) if output.len() + bytes.len() <= CHECK_BYTES => {
                    output.extend(bytes)
                }
                CommandEvent::Terminated(ended) => return Some((ended.code, output)),
                _ => {}
            }
        }
        None
    })
    .await;
    let Ok(Some((code, output))) = checked else {
        let _ = child.kill();
        tauri::async_runtime::spawn(crate::hold_admission_until_terminated(events, guard));
        return Err("The check did not finish. Try again.".into());
    };
    serde_json::from_slice::<Value>(&output)
        .ok()
        .filter(|found| matches!(code, Some(0) | Some(3)) && found["setups"].is_object())
        .ok_or_else(|| "The setup file cannot be read.".into())
}

#[tauri::command]
pub(crate) fn start_desktop_experiment(
    app: AppHandle,
    state: State<'_, Experiments>,
    action: Action,
) -> Result<Value, String> {
    let work = WorkGuard::begin()?;
    let mut process = state.process.lock().map_err(|_| UNAVAILABLE)?;
    if process.child.is_some() {
        return Err("Another step of private experiments is still active.".into());
    }
    let (mut api_url, mut token) = (String::new(), None);
    if matches!(action, Action::Work {}) {
        let profile = load_runner_profile()?;
        token = load_runner_token_value()?;
        api_url = profile
            .as_ref()
            .and_then(|profile| profile["api_url"].as_str())
            .unwrap_or_default()
            .to_string();
        if api_url.is_empty()
            || build_listener_start_plan(&api_url, false, profile.as_ref(), token.is_some())?
                ["can_start"]
                != true
        {
            return Err("Pair this machine first.".into());
        }
    }
    let runtime = infergrade_runner_engine::load_selected_llama_cpp_runtime();
    let words = arguments(&action, &setups_file()?, &runtime, &api_url)?;
    let (events, child) = spawn(&app, words, token)?;
    let pid = child.pid();
    process.child = Some(child);
    process.work = Some(work);
    process.shown = json!({"state": "running", "action": action.name(), "pid": pid, "line": null, "ending": null});
    let shown = process.shown.clone();
    drop(process);
    tauri::async_runtime::spawn(supervise(app, events, pid));
    Ok(shown)
}

async fn supervise(app: AppHandle, mut events: Receiver<CommandEvent>, pid: u32) {
    while let Some(event) = events.recv().await {
        let state = app.state::<Experiments>();
        let Ok(mut process) = state.process.lock() else {
            return;
        };
        if process.child.as_ref().map(CommandChild::pid) != Some(pid) {
            return;
        }
        match event {
            CommandEvent::Stderr(bytes) => {
                for line in String::from_utf8_lossy(&bytes).lines() {
                    if let Some(line) = shown_line(line) {
                        process.shown["line"] = json!(line);
                    }
                }
            }
            CommandEvent::Terminated(ended) => {
                process.shown["ending"] =
                    json!(ending(ended.code, process.shown["state"] == "stopping"));
                process.shown["state"] = json!("ended");
                process.child = None;
                process.work = None;
                return;
            }
            _ => {}
        }
    }
    // A closed channel does not prove that the process has ended. Keep the child and the guard.
    if let Ok(mut process) = app.state::<Experiments>().process.lock() {
        process.shown["line"] =
            json!("It is not certain that this has ended. Keep Runner open and try Stop.");
    }
}

/// Returns at once. The state stays "stopping" until the process has ended.
#[tauri::command]
pub(crate) fn stop_desktop_experiment(
    state: State<'_, Experiments>,
    expected_pid: u32,
) -> Result<Value, String> {
    let mut process = state.process.lock().map_err(|_| UNAVAILABLE)?;
    match process.child.as_ref().map(CommandChild::pid) {
        None => return Ok(json!({"state": "idle"})),
        Some(pid) if pid != expected_pid => {
            return Err("Another step is active now. Nothing was stopped.".into())
        }
        Some(pid) => interrupt(pid)?,
    }
    process.shown["state"] = json!("stopping");
    Ok(process.shown.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask(value: Value) -> Result<Action, serde_json::Error> {
        serde_json::from_value(value)
    }

    fn setup(name: &str, model: &str) -> Action {
        ask(
            json!({"action": "setup", "name": name, "model_path": model, "context_tokens": 8192,
                   "gpu_layers": 99, "replace": false}),
        )
        .expect("a valid request")
    }

    fn absolute(name: &str) -> String {
        std::env::temp_dir()
            .join(name)
            .to_str()
            .expect("a plain path")
            .into()
    }

    #[test]
    fn each_action_starts_one_fixed_command() {
        let (model, server) = (absolute("m.gguf"), absolute("llama-server"));
        let runtime = json!({"selection": {"binaries": {"server": server}}});
        let words = |action: &Action| {
            arguments(action, "S", &runtime, "https://hub.invalid").expect("words")
        };
        assert_eq!(
            words(&setup("small-q4", &model)),
            [
                "experimental-setup",
                "small-q4",
                "--setups",
                "S",
                "--model-file",
                &model,
                "--llama-server-path",
                &server,
                "--context-tokens",
                "8192",
                "--gpu-layers",
                "99"
            ]
        );
        let prepare = ask(json!({"action": "prepare", "benchmark": "aiperf"})).expect("prepare");
        assert_eq!(
            words(&prepare),
            ["public-benchmark", "prepare", "--harness", "aiperf"]
        );
        let work = ask(json!({"action": "work"})).expect("work");
        assert_eq!(
            words(&work),
            [
                "experimental-worker",
                "--setups",
                "S",
                "--api-url",
                "https://hub.invalid"
            ]
        );
    }

    #[test]
    fn nothing_else_can_be_asked_for() {
        for value in [
            json!({"action": "bench"}),
            json!({"action": "work", "api_url": "https://elsewhere.invalid"}),
            json!({"action": "work", "setups": "/tmp/other.json"}),
            json!({"action": "prepare"}),
        ] {
            assert!(ask(value).is_err());
        }
        let (model, server) = (absolute("m.gguf"), absolute("llama-server"));
        let runtime = json!({"selection": {"binaries": {"server": server}}});
        for name in ["", "--check", "Small", "a b", "a/b", &"a".repeat(65)] {
            assert!(arguments(&setup(name, &model), "S", &runtime, "").is_err());
        }
        for path in ["", "--replace", "m.gguf", &format!("{model}\n")] {
            assert!(arguments(&setup("a", path), "S", &runtime, "").is_err());
        }
        assert!(arguments(&setup("a", &model), "S", &json!({}), "").is_err());
        let other = ask(json!({"action": "prepare", "benchmark": "all"})).expect("a known shape");
        assert!(arguments(&other, "S", &runtime, "").is_err());
    }

    #[test]
    fn only_plain_lines_of_runner_reach_the_window() {
        for (line, shown) in [
            (
                "job xjob-0123456789abcdef",
                Some("Running a job from the queue"),
            ),
            ("loading the model", Some("loading the model")),
            (
                "waiting: another local model server is running\n",
                Some("waiting: another local model server is running"),
            ),
            (
                "error: the model file is not a GGUF file that can be read",
                Some("the model file is not a GGUF file that can be read"),
            ),
            ("could not download https://example.invalid/x", None),
            ("error: could not read /home/me/model.gguf", None),
            (r"error: could not read C:\Users\me\model.gguf", None),
            ("{\"answer\": \"text of a model\"}", None),
            ("", None),
        ] {
            assert_eq!(shown_line(line).as_deref(), shown, "{line}");
        }
        assert!(shown_line(&"a".repeat(201)).is_none());
    }

    #[test]
    fn a_stop_is_not_reported_as_a_failure() {
        assert_eq!(ending(Some(0), false), "done");
        assert_eq!(ending(Some(0), true), "stopped");
        assert_eq!(ending(Some(130), true), "stopped");
        for code in [None, Some(1), Some(2), Some(4)] {
            assert_eq!(ending(code, false), "failed");
            assert_eq!(ending(code, true), "failed");
        }
    }
}
