//! Private experiments: write one setup, prepare one benchmark, or run the jobs that the paired Hub queued.
//!
//! Python owns every rule and every file. This module starts one fixed command at a time, gives the pairing
//! token to the worker alone, and keeps the process under supervision until it has really ended. The window
//! gets sentences from the list below and numbers, never the text that a process printed.
use crate::{
    background::WorkGuard,
    load_runner_token_value, pairing_held_still,
    private_benchmark::{child_environment, interrupt},
    runner_config_dir, SIDECAR_BINARY_NAME,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use tauri::{async_runtime::Receiver, AppHandle, Manager, State};
use tauri_plugin_shell::{
    process::{CommandChild, CommandEvent},
    ShellExt,
};

const UNAVAILABLE: &str = "The state of private experiments is unavailable.";
const CHECK_BYTES: usize = 64 * 1024;
const NOT_USABLE: &str = "This cannot be used now.";

/// How a sentence of Runner starts, and what the window shows for it. A test in Python looks each start up.
const SENTENCES: &[(&str, &str)] = &[
    (
        "Reading the model file to record",
        "Reading the model file. This can take a minute.",
    ),
    (
        "the model file is not a GGUF file",
        "The model file is missing or is not a GGUF file.",
    ),
    (
        "the llama-server path is not a program",
        "The llama.cpp server is missing.",
    ),
    (
        "the %s changed while it was read",
        "A file changed while it was read. Try again when the download has finished.",
    ),
    (
        "this file already has a setup named",
        "This name is in use. Choose another name, or replace the setup.",
    ),
    (
        "this file already has %s setups, and the Hub takes no more",
        "There are already as many setups as can be offered. Replace one of them.",
    ),
    (
        "more than 64 setups could be offered",
        "There are more than 64 setups, so none can be offered. Remove some from the setup file.",
    ),
    (
        "another command is changing this setup file",
        "Another step is changing the setups. Try again.",
    ),
    (
        "the setup file is not a regular file",
        "The setup file cannot be read.",
    ),
    (
        "split GGUF files are not supported",
        "This model consists of several files. Choose a model in one file.",
    ),
    (
        "server.context_tokens or server.gpu_layers is out of range",
        "The context size or the number of GPU layers is out of range.",
    ),
    (
        "Runner does not start this server",
        "Runner does not start this server itself, so this app does not use it.",
    ),
    (
        "this copy of Runner does not carry",
        "This app does not carry this benchmark.",
    ),
    (
        "the harness is not prepared",
        "This benchmark is not prepared yet.",
    ),
    (
        "incomplete harness environment",
        "This benchmark has to be prepared again.",
    ),
    (
        "the harness environment is incomplete",
        "This benchmark has to be prepared again.",
    ),
    (
        "invalid harness preparation record",
        "This benchmark has to be prepared again.",
    ),
    (
        "the package environment",
        "This benchmark has to be prepared again.",
    ),
    (
        "a prepared file is missing",
        "This benchmark has to be prepared again.",
    ),
    (
        "the installed harness",
        "This benchmark has to be prepared again.",
    ),
    (
        "the pinned harness version is not installed",
        "This benchmark has to be prepared again.",
    ),
    (
        "the harness needs Python",
        "This benchmark needs Python 3.11, 3.12 or 3.13 on this machine.",
    ),
    (
        "Another harness preparation is running",
        "Another preparation is running. Try again later.",
    ),
    (
        "Cannot replace a harness during a benchmark",
        "A benchmark is running. Prepare again when it has ended.",
    ),
    (
        "could not download",
        "A download failed. Check the connection and try again.",
    ),
    (
        "could not fetch",
        "A download failed. Check the connection and try again.",
    ),
    (
        "installing the locked harness failed",
        "The benchmark could not be installed.",
    ),
    (
        "preparing %s",
        "Preparing the benchmark. This downloads files.",
    ),
    (
        "the Hub cannot be reached",
        "The Hub cannot be reached. Trying again.",
    ),
    ("the Hub is busy", "The Hub is busy. Trying again."),
    (
        "the Hub refused the claim",
        "The Hub did not accept this machine's request.",
    ),
    (
        "the Hub did not confirm the result",
        "The result is saved here and will be sent again.",
    ),
    ("already finished here", "Sending a saved result."),
    (
        "another experimental worker uses this folder",
        "The worker is already running on this machine.",
    ),
    (
        "another local model server or benchmark is running",
        "Waiting: another model server or benchmark is running.",
    ),
    (
        "another benchmark is running",
        "Waiting: another benchmark is running.",
    ),
    (
        "memory pressure is elevated or unknown",
        "Waiting: this machine is short of memory.",
    ),
    (
        "the port of the earlier attempt is in use",
        "Waiting: the port of the earlier attempt is in use.",
    ),
    (
        "this machine is not ready for this job",
        "A job went back to the queue: this machine is not ready for it.",
    ),
    (
        "this Runner has no setup with that name",
        "A job failed: this machine has no such setup.",
    ),
    (
        "Selected GPU hardware changed",
        "The chosen graphics card is missing or was replaced. Choose the cards again.",
    ),
    (
        "Cannot verify the saved GPU selection",
        "The chosen graphics cards cannot be checked. Look at the GPU settings.",
    ),
    (
        "GPU selection changed during this job",
        "A job failed: the choice of graphics cards changed while it ran. Queue it again.",
    ),
    (
        "The earlier panel has no saved GPU selection",
        "A job failed: it is not known on which graphics cards it began. Queue it again.",
    ),
    (
        "unknown panel",
        "A job failed: this app does not carry these questions.",
    ),
    (
        "the %s is missing or is not the requested file",
        "A file is missing or has changed since the setup was written.",
    ),
    (
        "the server exited while loading the model",
        "The model server ended while it loaded the model.",
    ),
    (
        "the server was not ready in time",
        "The model server was not ready in time.",
    ),
    (
        "the setup file is missing or has an unexpected shape",
        "There is no setup yet, or the setup file cannot be read.",
    ),
    ("loading the model", "Loading the model"),
];

#[derive(Default)]
pub(crate) struct Experiments {
    process: Mutex<Process>,
    checking: Arc<AtomicBool>,
}

/// One check at a time, also while a check that took too long is still ending.
struct Checking(Arc<AtomicBool>);

impl Checking {
    fn begin(checking: &Arc<AtomicBool>) -> Result<Self, String> {
        if checking.swap(true, Ordering::AcqRel) {
            return Err("A check is already running.".into());
        }
        Ok(Self(checking.clone()))
    }
}

impl Drop for Checking {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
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
            "--only-ready",
            "--setups",
            setups,
            "--api-url",
            api_url,
        ],
    };
    Ok(words.into_iter().map(String::from).collect())
}

fn known(sentence: &str) -> Option<&'static str> {
    SENTENCES
        .iter()
        .find(|(start, _)| match start.split_once("%s") {
            None => sentence.starts_with(start),
            Some((before, after)) => sentence
                .strip_prefix(before)
                .is_some_and(|rest| after.is_empty() || rest.contains(after)),
        })
        .map(|(_, shown)| *shown)
}

/// What the window shows for a line of Runner, or nothing if the line is not on the list.
pub(crate) fn shown_line(line: &str) -> Option<String> {
    let mut line = line.trim();
    if line.starts_with("job xjob-") {
        return Some("Running a job from the queue".into());
    }
    for start in ["error: ", "waiting: ", "not started: "] {
        line = line.strip_prefix(start).unwrap_or(line);
    }
    let words: Vec<&str> = line.split(' ').collect();
    let number = |word: &str| word.parse::<u32>().ok();
    match words[..] {
        [done, "of", all, "items", "answered"] => Some(format!(
            "{} of {} questions answered",
            number(done)?,
            number(all)?
        )),
        [many, "at", "a", "time"] => Some(format!(
            "Measuring with {} requests at a time",
            number(many)?
        )),
        _ => known(line).map(String::from),
    }
}

/// The answer of `experimental-setup --check` with names and sentences of our own, or nothing if it has another shape.
fn checked(output: &[u8]) -> Option<Value> {
    let found: Value = serde_json::from_slice(output).ok()?;
    let mut shown = serde_json::Map::new();
    for part in ["setups", "benchmarks", "jobs"] {
        let mut names = serde_json::Map::new();
        for (name, reason) in found.get(part)?.as_object()? {
            if !plain_name(name) {
                return None;
            }
            let reason = match reason {
                Value::Null => Value::Null,
                Value::String(reason) => json!(known(reason).unwrap_or(NOT_USABLE)),
                _ => return None,
            };
            names.insert(name.clone(), reason);
        }
        shown.insert(part.into(), names.into());
    }
    Some(shown.into())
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

pub(crate) fn spawn(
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

/// Names of the setups, benchmarks and job types with null, or the reason why one cannot be used now. No network.
#[tauri::command]
pub(crate) async fn check_desktop_experiments(
    app: AppHandle,
    state: State<'_, Experiments>,
) -> Result<Value, String> {
    let guard = (Checking::begin(&state.checking)?, WorkGuard::begin()?);
    let words = ["experimental-setup", "--check", "--setups", &setups_file()?].map(String::from);
    let (mut events, child) = spawn(&app, words.to_vec(), None)?;
    let answer = tokio::time::timeout(Duration::from_secs(120), async {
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
    let Ok(Some((code, output))) = answer else {
        let _ = child.kill();
        tauri::async_runtime::spawn(crate::hold_admission_until_terminated(events, guard));
        return Err("The check did not finish. Try again.".into());
    };
    matches!(code, Some(0) | Some(3))
        .then(|| checked(&output))
        .flatten()
        .ok_or_else(|| "The setup file cannot be read.".into())
}

/// The paired Hub and the token for it, for the worker alone.
pub(crate) fn worker_connection() -> Result<(String, String), String> {
    paired_worker().map(|(api_url, secret, _)| (api_url, secret))
}

/// The same with the runner that the token was issued for, all three from the one record.
pub(crate) fn paired_worker() -> Result<(String, String, String), String> {
    // Released on return, before the worker is started.
    let _pairing_guard = pairing_held_still()?;
    let token = load_runner_token_value()?.ok_or("Pair this machine first.")?;
    let api_url = token.hub().to_string();
    let secret = token
        .for_hub(&api_url)
        .map_err(|error| error.message().to_string())?
        .to_string();
    Ok((api_url, secret, token.runner_id().to_string()))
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
    let (api_url, token) = if matches!(action, Action::Work {}) {
        let (api_url, token) = worker_connection()?;
        (api_url, Some(token))
    } else {
        (String::new(), None)
    };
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
                "--only-ready",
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
    fn only_sentences_from_the_list_reach_the_window() {
        for (line, shown) in [
            (
                "job xjob-0123456789abcdef",
                Some("Running a job from the queue"),
            ),
            ("loading the model\n", Some("Loading the model")),
            ("12 of 30 items answered", Some("12 of 30 questions answered")),
            ("8 at a time", Some("Measuring with 8 requests at a time")),
            (
                "waiting: another local model server or benchmark is running",
                Some("Waiting: another model server or benchmark is running."),
            ),
            (
                "waiting: not started: this machine is not ready for this job",
                Some("A job went back to the queue: this machine is not ready for it."),
            ),
            (
                "error: the model file changed while it was read; try again when nothing writes to it",
                Some("A file changed while it was read. Try again when the download has finished."),
            ),
            (
                "error: could not download https://example.invalid/x: secret",
                Some("A download failed. Check the connection and try again."),
            ),
            (
                "error: this file already has 64 setups, and the Hub takes no more than 64 at once",
                Some("There are already as many setups as can be offered. Replace one of them."),
            ),
            (
                "waiting: more than 64 setups could be offered, and the Hub takes no more at once",
                Some("There are more than 64 setups, so none can be offered. Remove some from the setup file."),
            ),
            // Harmless characters are not enough.
            ("My name is Ada and my key is 12345", None),
            ("secret of 30 items answered", None),
            ("error: could not read model.gguf in the folder of Ada", None),
            ("{\"answer\": \"text of a model\"}", None),
            ("", None),
        ] {
            assert_eq!(shown_line(line).as_deref(), shown, "{line}");
        }
    }

    #[test]
    fn a_check_shows_names_and_known_reasons_only() {
        let look = |value: Value| checked(value.to_string().as_bytes());
        let found = look(json!({
            "setups": {"small-q4": null, "gone": "the model file is not a GGUF file that can be read"},
            "benchmarks": {"aiperf": "the harness is not prepared; run `x` first", "evalscope": "/home/ada/secret"},
            "jobs": {"public-benchmark": null}, "more": "/home/ada"
        }));
        assert_eq!(
            found,
            Some(json!({
                "setups": {"small-q4": null, "gone": "The model file is missing or is not a GGUF file."},
                "benchmarks": {"aiperf": "This benchmark is not prepared yet.", "evalscope": NOT_USABLE},
                "jobs": {"public-benchmark": null}
            }))
        );
        for wrong in [
            json!({"setups": {}, "benchmarks": {}}),
            json!({"setups": {"/home/ada": null}, "benchmarks": {}, "jobs": {}}),
            json!({"setups": {"a": 1}, "benchmarks": {}, "jobs": {}}),
            json!([]),
        ] {
            assert_eq!(look(wrong), None);
        }
        assert_eq!(checked(b"not json"), None);
    }

    #[test]
    fn one_check_at_a_time() {
        let checking = Arc::default();
        let first = Checking::begin(&checking).expect("the first check");
        assert!(Checking::begin(&checking).is_err());
        drop(first);
        assert!(Checking::begin(&checking).is_ok());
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
