//! Capability index runs that the paired Hub queues for this machine, taken while the app is open.
//!
//! Off until a person switches it on and names the folder for models. Then this module keeps one
//! `experimental-worker --capability-index` running under the app's own pairing. Python owns the queue,
//! the run and the sandbox. Here is only when the worker runs, and what the window says about it: fixed
//! sentences, numbers and plain names, never the text that a process printed.
//!
//! A worker that ended by itself is started again only where the reason has gone: a drive that is back, a
//! new pairing, a hold that a person ended. Everything else waits for a person, so nothing fails in a loop.
use crate::{background::WorkGuard, experiments, runner_config_dir, PAIRING_STATE_LOCK};
use serde_json::{json, Value};
use std::{
    any::Any,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard, OnceLock},
    time::Duration,
};
use tauri::{async_runtime::Receiver, AppHandle};
use tauri_plugin_shell::process::CommandEvent;

const SCHEMA: &str = "infergrade.desktop_index_worker.v1";
const UNAVAILABLE: &str = "The state of the index worker is unavailable.";
const LOOK_EVERY: Duration = Duration::from_secs(10);
/// A drive can be away for a moment when the computer wakes up.
const MISSES: u8 = 2;
/// A run ends its harness and its model server before the worker ends.
const STOP_WITHIN: Duration = Duration::from_secs(90);
const CLEAR_WITHIN: Duration = Duration::from_secs(60);
const HOLD: &str = "this machine is on hold: ";
const REFUSED: &str = "the Hub refused the claim (HTTP ";
/// The benchmarks by the names that the index gives them. A test in Python compares them.
const BENCHMARKS: &[&str] = &[
    "GPQA Diamond",
    "MMLU-Pro",
    "IFBench",
    "OpenAI MRCR",
    "LiveCodeBench v6",
    "tau2 retail",
    "AutomationBench",
    "BBEH mini",
    "SciCode",
    "BFCL single-turn",
    "BFCL multi-turn",
    "Terminal-Bench 2.1",
    "Terminal-Bench 4.1",
];
/// How a line of the worker starts, and what the window shows. A test in Python looks each start up.
const SENTENCES: &[(&str, &str)] = &[
    ("waiting for jobs", "Waiting for a run from your Hub."),
    (
        "the Hub did not confirm the result",
        "The result is saved here and will be sent again.",
    ),
    ("preparing ", "Preparing the run."),
    (
        "testing the programs in the sandbox",
        "Testing the programs that the model wrote, in Runner's sandbox.",
    ),
    ("loading the model", "Loading the model."),
    ("using the ", "The files that it needs are here already."),
];
/// How the line about a finished job starts, and what stays in the window until the next one.
const ENDINGS: &[(&str, &str)] = &[
    (
        "delivered the report of job ",
        "The last run was delivered to your Hub.",
    ),
    ("failed job ", "The last run failed. Your Hub shows why."),
    ("gave job ", "The last run went back to the queue."),
    ("ended job ", "Your Hub took the last run back."),
    (
        "the Hub has not confirmed how job ",
        "The last result is saved here and will be sent again.",
    ),
];

type Events = Receiver<CommandEvent>;

/// A started process: what it says, a handle that has to live as long as it does, and its id.
struct Started {
    events: Events,
    handle: Box<dyn Any + Send>,
    pid: u32,
}

struct Connection {
    api_url: String,
    secret: String,
    runner_id: String,
}

/// What the module needs from the app and the computer. The tests put stand-ins here.
trait Machine: Send {
    fn supported(&self) -> bool;
    fn connection(&self) -> Result<Connection, String>;
    /// Keeps the app open while the worker runs, and refuses where nothing new may start.
    fn admit(&self) -> Result<Box<dyn Any + Send>, String>;
    fn start(&self, words: Vec<String>, token: Option<String>) -> Result<Started, String>;
    fn interrupt(&self, pid: u32) -> Result<(), String>;
    /// Follow what a started worker says until it has ended.
    fn follow(&self, events: Events, pid: u32);
}

struct App(AppHandle);

impl Machine for App {
    fn supported(&self) -> bool {
        cfg!(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(target_os = "linux", target_arch = "x86_64")
        ))
    }
    fn connection(&self) -> Result<Connection, String> {
        let (api_url, secret, runner_id) = experiments::paired_worker()?;
        Ok(Connection {
            api_url,
            secret,
            runner_id,
        })
    }
    fn admit(&self) -> Result<Box<dyn Any + Send>, String> {
        Ok(Box::new(WorkGuard::begin_yielding()?))
    }
    fn start(&self, words: Vec<String>, token: Option<String>) -> Result<Started, String> {
        let (events, child) = experiments::spawn(&self.0, words, token)
            .map_err(|_| "The worker could not be started.")?;
        let pid = child.pid();
        Ok(Started {
            events,
            handle: Box::new(child),
            pid,
        })
    }
    fn interrupt(&self, pid: u32) -> Result<(), String> {
        crate::private_benchmark::interrupt(pid)
    }
    fn follow(&self, events: Events, pid: u32) {
        tauri::async_runtime::spawn(follow(keeper(), events, pid));
    }
}

// The setting ---------------------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
struct Settings {
    on: bool,
    folder: Option<Place>,
}

/// The folder for models and servers, and the drive that it was on when it was chosen.
#[derive(Clone, Debug, PartialEq)]
struct Place {
    path: PathBuf,
    drive: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Missing {
    Drive,
    Folder,
}

impl Place {
    fn choose(path: &str) -> Result<Self, String> {
        let chosen = Path::new(path);
        if path.len() > 4096 || path.chars().any(char::is_control) || !chosen.is_absolute() {
            return Err("Choose a folder on this computer.".into());
        }
        let path = chosen
            .canonicalize()
            .ok()
            .filter(|path| path.is_dir())
            .ok_or("This folder is not there. Choose another one.")?;
        if path.to_str().is_none() {
            return Err("This folder has a name that Runner cannot use.".into());
        }
        let drive = drive_of(&path).ok_or("This folder cannot be read. Choose another one.")?;
        Ok(Self { path, drive })
    }

    /// Why the folder cannot be used now. A folder of the same name that was left behind where the drive
    /// used to be is not the folder: a model written there would fill the wrong disk.
    fn missing(&self) -> Option<Missing> {
        match drive_of(&self.path) {
            Some(drive) if drive == self.drive && self.path.is_dir() => None,
            Some(drive) if drive == self.drive => Some(Missing::Folder),
            _ if drive_of(&self.drive).as_deref() == Some(&*self.drive) => Some(Missing::Folder),
            _ => Some(Missing::Drive),
        }
    }

    fn shown(&self) -> Value {
        let missing = self.missing();
        json!({
            "path": self.path.to_str(),
            "drive": self.drive.file_name().and_then(|name| name.to_str()),
            "missing": missing.map(|missing| match missing {
                Missing::Drive => "drive",
                Missing::Folder => "folder",
            }),
            "free_bytes": missing.is_none().then(|| free_bytes(&self.path)).flatten(),
        })
    }
}

/// Where the drive that holds this path begins: the highest folder above it on the same device.
#[cfg(unix)]
fn drive_of(path: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    let device = fs::metadata(path).ok()?.dev();
    path.ancestors()
        .take_while(|above| fs::metadata(above).is_ok_and(|found| found.dev() == device))
        .last()
        .map(Path::to_path_buf)
}
#[cfg(not(unix))]
fn drive_of(path: &Path) -> Option<PathBuf> {
    fs::metadata(path).ok()?;
    path.ancestors().last().map(Path::to_path_buf)
}

#[cfg(unix)]
fn free_bytes(path: &Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut found = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // statvfs fills the whole buffer when it succeeds, and the path lives through the call.
    if unsafe { libc::statvfs(path.as_ptr(), found.as_mut_ptr()) } != 0 {
        return None;
    }
    let found = unsafe { found.assume_init() };
    // The two fields are of other widths on macOS and Linux.
    #[allow(clippy::unnecessary_cast)]
    (found.f_bavail as u64).checked_mul(found.f_frsize as u64)
}
#[cfg(not(unix))]
fn free_bytes(_path: &Path) -> Option<u64> {
    None
}

/// Anything but a whole setting that this version wrote is off.
fn read_settings(file: &Path) -> Settings {
    let read = || -> Option<Settings> {
        if fs::metadata(file).ok()?.len() > 16 * 1024 {
            return None;
        }
        let found: Value = serde_json::from_slice(&fs::read(file).ok()?).ok()?;
        if found["schema_version"] != SCHEMA {
            return None;
        }
        let path = |name: &str| {
            found[name]
                .as_str()
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
        };
        let folder = path("folder")
            .zip(path("drive"))
            .map(|(path, drive)| Place { path, drive });
        Some(Settings {
            on: found["on"] == true && folder.is_some(),
            folder,
        })
    };
    read().unwrap_or_default()
}

fn write_settings(file: &Path, settings: &Settings) -> Result<(), String> {
    let folder = settings.folder.as_ref();
    let text = json!({
        "schema_version": SCHEMA,
        "on": settings.on,
        "folder": folder.and_then(|place| place.path.to_str()),
        "drive": folder.and_then(|place| place.drive.to_str()),
    })
    .to_string();
    let temporary = file.with_extension(format!("{}.tmp", std::process::id()));
    let write = || -> std::io::Result<()> {
        fs::create_dir_all(file.parent().unwrap_or(Path::new(".")))?;
        let mut out = fs::File::create(&temporary)?;
        out.write_all(text.as_bytes())?;
        out.sync_all()?;
        fs::rename(&temporary, file)
    };
    write().map_err(|_| {
        let _ = fs::remove_file(&temporary);
        "The setting could not be saved, so nothing was changed.".into()
    })
}

// What the worker says ------------------------------------------------------------------------------

/// Why no worker runs although the setting is on.
#[derive(Clone, Debug, PartialEq)]
enum Why {
    Unsupported,
    NoFolder,
    Missing(Missing),
    NotPaired,
    /// The Hub refuses this machine's pairing.
    PairingRefused,
    /// The Hub has the feature switched off, for everybody (404) or for this account (403).
    NotSwitchedOn,
    /// A program that a model wrote may still run here. The ids are the ones that the worker named.
    Hold(Vec<u32>),
    AnotherWorker,
    /// Something else in the app has to end first.
    Busy(String),
    Failed,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Job {
    tier: Option<String>,
    batch: Option<u32>,
    model: Option<String>,
    /// Number, of how many, and the name if it is one of ours.
    benchmark: Option<(u32, u32, Option<&'static str>)>,
    answered: Option<(u32, u32)>,
}

fn plain(name: &str) -> Option<String> {
    let good = |byte: u8| byte.is_ascii_alphanumeric() || b"._-".contains(&byte);
    (!name.is_empty() && name.len() <= 64 && name.bytes().all(good)).then(|| name.into())
}

fn of(text: &str) -> Option<(u32, u32)> {
    let (count, whole) = text.split_once(" of ")?;
    Some((count.parse().ok()?, whole.parse().ok()?))
}

/// `job xjob-…: capability-index, tier quick, batch 2, model NAME`
fn job_in(line: &str) -> Option<Job> {
    let asked = line.strip_prefix("job xjob-")?;
    let mut job = Job::default();
    for part in asked.split(", ") {
        match part.split_once(' ') {
            Some(("tier", name)) => job.tier = plain(name),
            Some(("batch", number)) => job.batch = number.parse().ok(),
            Some(("model", name)) => job.model = plain(name),
            _ => {}
        }
    }
    Some(job)
}

/// `[2 of 4] GPQA Diamond, <panel>`
fn benchmark_in(line: &str) -> Option<(u32, u32, Option<&'static str>)> {
    let (place, rest) = line.strip_prefix('[')?.split_once("] ")?;
    let (number, whole) = of(place)?;
    let (name, _) = rest.rsplit_once(", ")?;
    let name = BENCHMARKS.iter().find(|known| **known == name).copied();
    Some((number, whole, name))
}

/// `  NAME: 1.2 of 21.7 GB`, of a file that is fetched. The name stays here.
fn fetched_in(line: &str) -> Option<String> {
    let (_, sizes) = line.strip_suffix(" GB")?.rsplit_once(": ")?;
    let (there, whole) = sizes.split_once(" of ")?;
    let (there, whole): (f64, f64) = (there.parse().ok()?, whole.parse().ok()?);
    (0.0..1e6)
        .contains(&whole)
        .then(|| format!("Fetching a file: {there:.1} of {whole:.1} GB."))
}

/// The process ids of the worker's own sentence: `Check and end PID 12, 34 first.`
fn pids_in(line: &str) -> Vec<u32> {
    line.split_once("Check and end PID ")
        .and_then(|(_, rest)| rest.split_once(" first"))
        .map(|(pids, _)| {
            pids.split(", ")
                .filter_map(|pid| pid.parse().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Why the worker is about to end, where this line says it.
fn ending_in(line: &str) -> Option<Why> {
    let said = line.strip_prefix("error: ").unwrap_or(line);
    if said.starts_with(HOLD) {
        return Some(Why::Hold(pids_in(said)));
    }
    if line == said {
        return None;
    }
    Some(if let Some(rest) = said.strip_prefix(REFUSED) {
        match rest.trim_end_matches(')') {
            "403" | "404" => Why::NotSwitchedOn,
            "401" => Why::PairingRefused,
            _ => Why::Failed,
        }
    } else if said.starts_with("Runner token revoked or expired") {
        Why::PairingRefused
    } else if said.starts_with("another experimental worker uses this folder") {
        Why::AnotherWorker
    } else {
        Why::Failed
    })
}

// The keeper ----------------------------------------------------------------------------------------

struct Running {
    pid: u32,
    stopping: bool,
    _handle: Box<dyn Any + Send>,
    _admitted: Box<dyn Any + Send>,
}

#[derive(Default)]
struct Keeper {
    machine: Option<Box<dyn Machine>>,
    /// Where the setting and the worker's state are.
    home: PathBuf,
    settings: Settings,
    running: Option<Running>,
    why: Option<Why>,
    job: Option<Job>,
    line: Option<String>,
    last: Option<&'static str>,
    /// Where the worker that runs or ran last keeps its jobs. A hold is ended there.
    state: Option<PathBuf>,
    clearing: bool,
    misses: u8,
    /// How many ask for quiet: a change of the pairing, an update, the app that quits.
    quiet: usize,
}

fn keeper() -> &'static Mutex<Keeper> {
    static KEEPER: OnceLock<Mutex<Keeper>> = OnceLock::new();
    KEEPER.get_or_init(Mutex::default)
}

fn hold(keeper: &Mutex<Keeper>) -> Result<MutexGuard<'_, Keeper>, String> {
    keeper.lock().map_err(|_| UNAVAILABLE.into())
}

impl Keeper {
    fn file(&self) -> PathBuf {
        self.home.join("desktop-index-worker.json")
    }

    /// Start the worker if it should run and can. Otherwise `why` says what is in the way.
    fn start(&mut self) {
        if !self.settings.on || self.quiet > 0 || self.running.is_some() || self.clearing {
            return;
        }
        self.job = None;
        self.line = None;
        self.misses = 0;
        self.why = self.try_start().err();
    }

    fn try_start(&mut self) -> Result<(), Why> {
        let machine = self.machine.as_ref().ok_or(Why::Failed)?;
        if !machine.supported() {
            return Err(Why::Unsupported);
        }
        let place = self.settings.folder.as_ref().ok_or(Why::NoFolder)?;
        if let Some(missing) = place.missing() {
            return Err(Why::Missing(missing));
        }
        let paired = machine.connection().map_err(|_| Why::NotPaired)?;
        // The id becomes a folder's name.
        if infergrade_runner_engine::validate_hub_path_id(&paired.runner_id, "runner_id").is_err() {
            return Err(Why::NotPaired);
        }
        // One folder for each identity: what an earlier pairing claimed is not this one's.
        let state = self.home.join("index-worker").join(&paired.runner_id);
        let (Some(folder), Some(kept)) = (place.path.to_str(), state.to_str()) else {
            return Err(Why::Failed);
        };
        let words = [
            "experimental-worker",
            "--capability-index",
            "--files",
            folder,
            "--state",
            kept,
            "--api-url",
            &paired.api_url,
        ]
        .map(String::from);
        let admitted = machine.admit().map_err(Why::Busy)?;
        let started = machine
            .start(words.to_vec(), Some(paired.secret))
            .map_err(|_| Why::Failed)?;
        machine.follow(started.events, started.pid);
        self.running = Some(Running {
            pid: started.pid,
            stopping: false,
            _handle: started.handle,
            _admitted: admitted,
        });
        self.state = Some(state);
        Ok(())
    }

    /// Ask the worker to end in order: a job goes back to the queue and continues there later.
    fn stop(&mut self) -> Result<(), String> {
        let (Some(running), Some(machine)) = (self.running.as_mut(), self.machine.as_ref()) else {
            return Ok(());
        };
        if !running.stopping {
            machine.interrupt(running.pid)?;
            running.stopping = true;
        }
        Ok(())
    }

    fn change(&mut self, on: bool, folder: Option<&str>) -> Result<(), String> {
        let folder = match folder {
            Some(path) => Some(Place::choose(path)?),
            None => self.settings.folder.clone(),
        };
        if on && folder.is_none() {
            return Err("Choose the folder for models first.".into());
        }
        let wanted = Settings { on, folder };
        let moved = wanted.folder != self.settings.folder;
        write_settings(&self.file(), &wanted)?;
        self.settings = wanted;
        if !on {
            self.last = None;
            if !matches!(self.why, Some(Why::Hold(_))) {
                self.why = None; // a hold is about this computer, and stays in the window
            }
        }
        if !on || moved {
            self.stop()?; // where it is still on, it starts again with the new folder when it has ended
        }
        self.start();
        Ok(())
    }

    fn hear(&mut self, pid: u32, text: &str) {
        if self.running.as_ref().map(|running| running.pid) != Some(pid) {
            return;
        }
        for line in text.lines() {
            self.hear_line(line.trim());
        }
    }

    fn hear_line(&mut self, line: &str) {
        if let Some(why) = ending_in(line) {
            self.why = Some(why);
        } else if let Some(job) = job_in(line) {
            self.job = Some(job);
            self.line = Some("Preparing the run.".into());
        } else if let Some((_, ended)) = ENDINGS.iter().find(|(start, _)| line.starts_with(start)) {
            self.job = None;
            self.line = None;
            self.last = Some(ended);
        } else if let (Some(benchmark), Some(job)) = (benchmark_in(line), self.job.as_mut()) {
            job.benchmark = Some(benchmark);
            job.answered = None;
            self.line = None;
        } else if let (Some(count), Some(job)) = (
            line.strip_suffix(" items answered").and_then(of),
            self.job.as_mut(),
        ) {
            job.answered = Some(count);
            self.line = None;
        } else if line.starts_with("reply limit ") {
            // What ran out of room is asked again: a new count begins.
            if let Some(job) = self.job.as_mut() {
                job.answered = None;
            }
        } else if let Some(shown) = SENTENCES
            .iter()
            .find(|(start, _)| line.starts_with(start))
            .map(|(_, shown)| shown.to_string())
            .or_else(|| fetched_in(line))
            .or_else(|| experiments::shown_line(line))
        {
            self.line = Some(shown);
        }
    }

    fn ended(&mut self, pid: u32) {
        if self.running.as_ref().map(|running| running.pid) != Some(pid) {
            return;
        }
        let asked = self.running.take().is_some_and(|running| running.stopping);
        self.job = None;
        self.line = None;
        // A hold stands however the worker ended.
        if matches!(self.why, Some(Why::Hold(_))) {
            return;
        }
        if asked {
            self.why = None;
            self.start();
        } else if self.settings.on {
            self.why.get_or_insert(Why::Failed);
        }
    }

    /// Look at the folder: stop a worker whose drive went away, and start again when it is back.
    fn look(&mut self) {
        let Some(place) = self.settings.folder.as_ref().filter(|_| self.settings.on) else {
            return;
        };
        let missing = place.missing();
        if self.running.is_none() {
            if missing.is_none() && matches!(self.why, Some(Why::Missing(_))) {
                self.start();
            }
            return;
        }
        self.misses = if missing.is_some() {
            self.misses.saturating_add(1)
        } else {
            0
        };
        if self.misses >= MISSES {
            let _ = self.stop(); // looked at again next time
        }
    }

    fn status(&self) -> Value {
        let state = match (&self.running, &self.why, &self.job) {
            (_, Some(Why::Hold(_)), _) => "hold",
            (Some(running), ..) if running.stopping => "stopping",
            (Some(_), _, Some(_)) => "running",
            (Some(_), ..) => "waiting",
            _ if self.clearing => "clearing",
            _ if !self.settings.on => "off",
            (None, why, _) => match why {
                Some(Why::Unsupported) => "unsupported",
                Some(Why::NoFolder) => "no_folder",
                Some(Why::Missing(Missing::Drive)) => "drive_missing",
                Some(Why::Missing(Missing::Folder)) => "folder_missing",
                Some(Why::NotPaired) => "not_paired",
                Some(Why::PairingRefused) => "pairing_refused",
                Some(Why::NotSwitchedOn) => "not_switched_on",
                Some(Why::AnotherWorker) => "another_worker",
                Some(Why::Busy(_)) => "busy",
                Some(Why::Failed | Why::Hold(_)) => "failed",
                None => "stopped",
            },
        };
        json!({
            "schema_version": SCHEMA,
            "supported": self.machine.as_ref().is_some_and(|machine| machine.supported()),
            "on": self.settings.on,
            "folder": self.settings.folder.as_ref().map(Place::shown),
            "state": state,
            "line": self.line,
            "last": self.last,
            "busy": match &self.why { Some(Why::Busy(words)) => Some(words), _ => None },
            "hold": match &self.why { Some(Why::Hold(pids)) => Some(json!({"pids": pids})), _ => None },
            "job": self.job.as_ref().map(|job| json!({
                "tier": job.tier,
                "batch": job.batch,
                "model": job.model,
                "benchmark": job.benchmark.map(|(number, of, name)| json!({"number": number, "of": of, "name": name})),
                "answered": job.answered.map(|(count, of)| json!({"count": count, "of": of})),
            })),
        })
    }
}

async fn follow(keeper: &'static Mutex<Keeper>, mut events: Events, pid: u32) {
    while let Some(event) = events.recv().await {
        let Ok(mut state) = keeper.lock() else {
            return;
        };
        match event {
            CommandEvent::Stderr(bytes) => state.hear(pid, &String::from_utf8_lossy(&bytes)),
            CommandEvent::Terminated(_) => return state.ended(pid),
            _ => {}
        }
    }
    // A closed channel does not prove that the process has ended, so it stays on record as running.
}

/// No worker runs or starts while this lives. When the last one goes, the worker starts again if it should.
pub(crate) struct Quiet(&'static Mutex<Keeper>);

impl Quiet {
    fn ask(keeper: &'static Mutex<Keeper>) -> Result<Self, String> {
        let mut state = hold(keeper)?;
        state.quiet += 1;
        let quiet = Self(keeper);
        let stopped = state.stop();
        drop(state); // the guard's end needs the lock
        stopped.map(|()| quiet)
    }

    async fn wait(self, patience: Duration) -> Result<Self, String> {
        let until = tokio::time::Instant::now() + patience;
        while hold(self.0)?.running.is_some() {
            if tokio::time::Instant::now() >= until {
                return Err(
                    "The capability index run has not stopped yet. Keep Runner open and try again."
                        .into(),
                );
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        Ok(self)
    }
}

impl Drop for Quiet {
    fn drop(&mut self) {
        let Ok(mut state) = self.0.lock() else {
            return;
        };
        state.quiet = state.quiet.saturating_sub(1);
        let again = state.quiet == 0 && state.settings.on && state.machine.is_some();
        drop(state);
        if again {
            let keeper = self.0;
            tauri::async_runtime::spawn(async move {
                // Whoever changes the pairing still holds it when this guard goes.
                drop(PAIRING_STATE_LOCK.read().await);
                if let Ok(mut state) = keeper.lock() {
                    state.start();
                }
            });
        }
    }
}

/// Before the pairing changes: the worker has ended, and none starts with the old one.
pub(crate) async fn quiet() -> Result<Quiet, String> {
    Quiet::ask(keeper())?.wait(STOP_WITHIN).await
}

/// After this machine was paired where no worker could run before.
pub(crate) fn paired() {
    if let Ok(mut state) = keeper().lock() {
        state.quiet += 1;
    }
    drop(Quiet(keeper()));
}

/// The app is about to end and cannot wait any more. The worker hears it and ends in order by itself.
pub(crate) fn interrupt_now() {
    if let Ok(mut state) = keeper().lock() {
        state.quiet += 1;
        let _ = state.stop();
    }
}

pub(crate) fn initialize(app: &AppHandle) {
    let Ok(home) = runner_config_dir() else {
        return;
    };
    let app = app.clone();
    if let Ok(mut state) = keeper().lock() {
        state.home = home;
        state.settings = read_settings(&state.file());
        state.machine = Some(Box::new(App(app)));
        state.quiet += 1;
    }
    tauri::async_runtime::spawn(async {
        drop(Quiet(keeper()));
        loop {
            tokio::time::sleep(LOOK_EVERY).await;
            if let Ok(mut state) = keeper().lock() {
                state.look();
            }
        }
    });
}

// What the window can ask ---------------------------------------------------------------------------

/// Reads what is known. It starts nothing and asks no Hub.
#[tauri::command]
pub(crate) async fn desktop_index_worker_status() -> Result<Value, String> {
    Ok(hold(keeper())?.status())
}

/// Switch it on or off, or name another folder. Off also stops a run, which goes back to the queue.
#[tauri::command]
pub(crate) async fn set_desktop_index_worker(
    on: bool,
    folder: Option<String>,
) -> Result<Value, String> {
    let mut state = hold(keeper())?;
    state.change(on, folder.as_deref())?;
    Ok(state.status())
}

/// Try once more after an ending that waits for a person. A hold stays.
#[tauri::command]
pub(crate) async fn retry_desktop_index_worker() -> Result<Value, String> {
    let mut state = hold(keeper())?;
    if !matches!(state.why, Some(Why::Hold(_))) {
        state.start();
    }
    Ok(state.status())
}

/// For an update that restarts the app: the worker ends and stays quiet until `resume`, or until the app is open again.
#[tauri::command]
pub(crate) async fn pause_desktop_index_worker() -> Result<(), String> {
    let paused = quiet().await?;
    if let Ok(mut slot) = paused_for_update().lock() {
        slot.get_or_insert(paused);
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn resume_desktop_index_worker() -> Result<(), String> {
    let paused = paused_for_update().lock().map_err(|_| UNAVAILABLE)?.take();
    drop(paused);
    Ok(())
}

fn paused_for_update() -> &'static Mutex<Option<Quiet>> {
    static PAUSED: OnceLock<Mutex<Option<Quiet>>> = OnceLock::new();
    PAUSED.get_or_init(Mutex::default)
}

/// End the hold, after a person has said that they looked. `pids` are the ones that the window showed them.
#[tauri::command]
pub(crate) async fn clear_desktop_index_hold(pids: Vec<u32>) -> Result<Value, String> {
    clear_hold(keeper(), pids).await?;
    Ok(hold(keeper())?.status())
}

async fn clear_hold(keeper: &Mutex<Keeper>, pids: Vec<u32>) -> Result<(), String> {
    let (mut events, handle) = {
        let mut state = hold(keeper)?;
        if state.running.is_some() || state.clearing {
            return Err("The worker is still ending. Try again in a moment.".into());
        }
        if state.why != Some(Why::Hold(pids)) {
            return Err("What is on hold has changed. Read it again first.".into());
        }
        let kept = state.state.as_ref().and_then(|path| path.to_str());
        let kept = kept.ok_or(UNAVAILABLE)?;
        let words = ["experimental-worker", "--clear-hold", "--state", kept].map(String::from);
        let machine = state.machine.as_ref().ok_or(UNAVAILABLE)?;
        let started = machine.start(words.to_vec(), None)?;
        state.clearing = true;
        (started.events, started.handle)
    };
    let cleared = tokio::time::timeout(CLEAR_WITHIN, async {
        while let Some(event) = events.recv().await {
            if let CommandEvent::Terminated(ended) = event {
                return ended.code == Some(0);
            }
        }
        false
    })
    .await
    .unwrap_or(false);
    drop(handle);
    let mut state = hold(keeper)?;
    state.clearing = false;
    if !cleared {
        return Err("The hold could not be ended, so it still stands.".into());
    }
    state.why = None;
    state.start();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    };
    use tauri::async_runtime::Sender;
    use tauri_plugin_shell::process::TerminatedPayload;

    /// The app, the credential store and the processes, all made up. No test here starts a program,
    /// opens a window or reads a real pairing.
    #[derive(Default)]
    struct Seen {
        started: Vec<(Vec<String>, Option<String>)>,
        interrupted: Vec<u32>,
        voices: Vec<Sender<CommandEvent>>,
        runner: Option<&'static str>,
        refuses: Option<&'static str>,
        unsupported: bool,
        admitted: Arc<()>,
    }
    struct StandIn(Arc<Mutex<Seen>>, &'static Mutex<Keeper>);

    impl Machine for StandIn {
        fn supported(&self) -> bool {
            !self.0.lock().unwrap().unsupported
        }
        fn connection(&self) -> Result<Connection, String> {
            let runner = self.0.lock().unwrap().runner;
            Ok(Connection {
                api_url: "https://hub.invalid".into(),
                secret: "the-token".into(),
                runner_id: runner.ok_or("Pair this machine first.")?.into(),
            })
        }
        fn admit(&self) -> Result<Box<dyn Any + Send>, String> {
            let seen = self.0.lock().unwrap();
            match seen.refuses {
                Some(words) => Err(words.into()),
                None => Ok(Box::new(seen.admitted.clone())),
            }
        }
        fn start(&self, words: Vec<String>, token: Option<String>) -> Result<Started, String> {
            let mut seen = self.0.lock().unwrap();
            let (voice, events) = tauri::async_runtime::channel(16);
            seen.started.push((words, token));
            seen.voices.push(voice);
            Ok(Started {
                events,
                handle: Box::new(()),
                pid: 100 + seen.started.len() as u32,
            })
        }
        fn interrupt(&self, pid: u32) -> Result<(), String> {
            self.0.lock().unwrap().interrupted.push(pid);
            Ok(())
        }
        fn follow(&self, events: Events, pid: u32) {
            tauri::async_runtime::spawn(follow(self.1, events, pid));
        }
    }

    struct Bench {
        keeper: &'static Mutex<Keeper>,
        seen: Arc<Mutex<Seen>>,
        home: PathBuf,
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.home);
        }
    }

    impl Bench {
        fn new() -> Self {
            static NUMBER: AtomicU32 = AtomicU32::new(0);
            let home = std::env::temp_dir().join(format!(
                "infergrade-index-worker-{}-{}",
                std::process::id(),
                NUMBER.fetch_add(1, Ordering::SeqCst)
            ));
            let _ = fs::remove_dir_all(&home);
            fs::create_dir_all(home.join("models")).unwrap();
            let home = home.canonicalize().unwrap();
            let keeper: &'static Mutex<Keeper> = Box::leak(Box::default());
            let seen = Arc::new(Mutex::new(Seen {
                runner: Some("runner_one"),
                ..Seen::default()
            }));
            {
                let mut state = keeper.lock().unwrap();
                state.home = home.clone();
                state.machine = Some(Box::new(StandIn(seen.clone(), keeper)));
            }
            Self { keeper, seen, home }
        }
        fn switched_on() -> Self {
            let bench = Self::new();
            bench.change(true).unwrap();
            bench
        }
        fn models(&self) -> String {
            self.home.join("models").to_str().unwrap().into()
        }
        fn change(&self, on: bool) -> Result<(), String> {
            self.state().change(on, Some(&self.models()))
        }
        fn state(&self) -> MutexGuard<'static, Keeper> {
            self.keeper.lock().unwrap()
        }
        fn shown(&self) -> Value {
            self.state().status()
        }
        fn pid(&self) -> u32 {
            self.state().running.as_ref().expect("a running worker").pid
        }
        fn hear(&self, line: &str) {
            let pid = self.pid();
            self.state().hear(pid, line);
        }
        fn end(&self) {
            let pid = self.pid();
            self.state().ended(pid);
        }
        fn starts(&self) -> usize {
            self.seen.lock().unwrap().started.len()
        }
        fn interrupts(&self) -> Vec<u32> {
            self.seen.lock().unwrap().interrupted.clone()
        }
        /// The process that was started last ends with this code.
        async fn terminate(&self, code: i32) {
            let voice = self.seen.lock().unwrap().voices.last().unwrap().clone();
            let ended = TerminatedPayload {
                code: Some(code),
                signal: None,
            };
            voice.send(CommandEvent::Terminated(ended)).await.unwrap();
        }
        async fn until(&self, what: impl Fn(&Self) -> bool) {
            for _ in 0..500 {
                if what(self) {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            panic!("it did not come to that: {}", self.shown());
        }
    }

    #[test]
    fn it_is_off_until_a_person_switches_it_on_and_names_a_folder() {
        let bench = Bench::new();
        assert_eq!(
            (bench.shown()["on"].clone(), bench.shown()["state"].clone()),
            (json!(false), json!("off"))
        );
        bench.state().start();
        bench.state().look();
        assert_eq!(bench.starts(), 0);
        assert!(bench
            .state()
            .change(true, None)
            .unwrap_err()
            .contains("folder"));
        for wrong in ["", "models", "/no/such/folder", "/tmp\n"] {
            assert!(
                bench.state().change(true, Some(wrong)).is_err(),
                "{wrong:?}"
            );
        }
        assert_eq!(bench.starts(), 0);
        bench.change(true).unwrap();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (1, json!("waiting"))
        );
    }

    #[test]
    fn one_worker_runs_under_the_apps_own_pairing_and_the_token_is_no_argument() {
        let bench = Bench::switched_on();
        let state = bench.home.join("index-worker").join("runner_one");
        let (words, token) = bench.seen.lock().unwrap().started[0].clone();
        assert_eq!(
            words,
            [
                "experimental-worker",
                "--capability-index",
                "--files",
                &bench.models(),
                "--state",
                state.to_str().unwrap(),
                "--api-url",
                "https://hub.invalid"
            ]
        );
        assert_eq!(token.as_deref(), Some("the-token"));
        assert!(!words.iter().any(|word| word.contains("the-token")));
        assert!(!fs::read_to_string(bench.state().file())
            .unwrap()
            .contains("the-token"));
        assert!(!bench.shown().to_string().contains("the-token"));
        bench.state().start();
        bench.change(true).unwrap();
        assert_eq!(bench.starts(), 1);
        // It keeps the app's work guard as long as it runs, and no longer.
        let admitted = bench.seen.lock().unwrap().admitted.clone();
        assert_eq!(Arc::strong_count(&admitted), 3);
        bench.end();
        assert_eq!(Arc::strong_count(&admitted), 2);
    }

    #[test]
    fn the_setting_comes_back_when_the_app_opens_and_anything_odd_in_the_file_is_off() {
        let bench = Bench::switched_on();
        let file = bench.state().file();
        let saved = read_settings(&file);
        assert!(saved.on);
        assert_eq!(saved, bench.state().settings);
        for text in [
            "",
            "[]",
            r#"{"on": true}"#,
            r#"{"schema_version": "infergrade.desktop_index_worker.v1", "on": true}"#,
            r#"{"schema_version": "infergrade.desktop_index_worker.v1", "on": true, "folder": "models", "drive": "/"}"#,
            r#"{"schema_version": "other", "on": true, "folder": "/", "drive": "/"}"#,
        ] {
            fs::write(&file, text).unwrap();
            assert!(!read_settings(&file).on, "{text}");
        }
        assert_eq!(read_settings(&bench.home.join("none")), Settings::default());
    }

    #[test]
    fn switching_off_stops_the_worker_in_order_and_it_stays_off() {
        let bench = Bench::switched_on();
        bench.change(false).unwrap();
        assert_eq!(
            (bench.interrupts(), bench.shown()["state"].clone()),
            (vec![101], json!("stopping"))
        );
        bench.change(false).unwrap();
        assert_eq!(bench.interrupts(), [101]); // asked once
        bench.end();
        bench.state().look();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (1, json!("off"))
        );
        // Off and on again while it is still ending: the next one starts when this one has ended.
        bench.change(true).unwrap();
        bench.change(false).unwrap();
        bench.change(true).unwrap();
        assert_eq!(bench.starts(), 2);
        bench.end();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (3, json!("waiting"))
        );
    }

    #[test]
    fn the_window_hears_what_runs_and_how_far_in_words_of_our_own() {
        let bench = Bench::switched_on();
        for (line, field, value) in [
            ("waiting for jobs", "/line", json!("Waiting for a run from your Hub.")),
            ("job xjob-0123456789abcdef: capability-index, tier quick, batch 2, model spark-x2.6-4b", "/state", json!("running")),
            ("fetching m.gguf, 21.7 GB", "/job", json!({"tier": "quick", "batch": 2, "model": "spark-x2.6-4b", "benchmark": null, "answered": null})),
            ("  secret-name.gguf: 1.2 of 21.7 GB", "/line", json!("Fetching a file: 1.2 of 21.7 GB.")),
            ("[2 of 4] GPQA Diamond, gpqa-diamond-50-v1", "/job/benchmark", json!({"number": 2, "of": 4, "name": "GPQA Diamond"})),
            ("   31 of 50 items answered", "/job/answered", json!({"count": 31, "of": 50})),
            ("   reply limit 32768: 21 of 50 items, 4 at once", "/job/answered", Value::Null),
            ("[3 of 4] Text of a model, panel", "/job/benchmark", json!({"number": 3, "of": 4, "name": null})),
            ("   testing the programs in the sandbox", "/line", json!("Testing the programs that the model wrote, in Runner's sandbox.")),
            ("My name is Ada and my key is 12345", "/line", json!("Testing the programs that the model wrote, in Runner's sandbox.")),
            ("delivered the report of job xjob-0123456789abcdef to the Hub", "/last", json!("The last run was delivered to your Hub.")),
        ] {
            bench.hear(line);
            assert_eq!(bench.shown().pointer(field), Some(&value), "{line}");
        }
        assert_eq!(bench.shown()["state"], "waiting");
        bench.hear(
            "job xjob-0123456789abcdef: capability-index, tier <b>, batch x, model /Users/ada/m",
        );
        assert_eq!(
            bench.shown()["job"],
            json!({"tier": null, "batch": null, "model": null, "benchmark": null, "answered": null})
        );
        assert!(!bench.shown().to_string().contains("ada"));
        // Words of a worker that has been replaced say nothing about this one.
        bench
            .state()
            .hear(7, "waiting: another benchmark is running");
        assert_eq!(bench.shown()["line"], "Preparing the run.");
    }

    #[test]
    fn a_hub_that_has_it_switched_off_is_said_and_not_asked_again_by_itself() {
        for code in [403, 404] {
            let bench = Bench::switched_on();
            bench.hear(&format!("error: the Hub refused the claim (HTTP {code})"));
            bench.end();
            for _ in 0..5 {
                bench.state().look();
            }
            assert_eq!(
                (bench.starts(), bench.shown()["state"].clone()),
                (1, json!("not_switched_on"))
            );
            // A person can ask again.
            bench.state().start();
            assert_eq!(bench.starts(), 2);
        }
        for (line, state) in [
            ("error: the Hub refused the claim (HTTP 400)", "failed"),
            (
                "error: the Hub refused the claim (HTTP 401)",
                "pairing_refused",
            ),
            (
                "error: Runner token revoked or expired. Run 'infergrade pair' to re-pair.",
                "pairing_refused",
            ),
            (
                "error: another experimental worker uses this folder",
                "another_worker",
            ),
            ("error: something with /Users/ada in it", "failed"),
        ] {
            let bench = Bench::switched_on();
            bench.hear(line);
            bench.end();
            bench.state().look();
            assert_eq!(
                (bench.starts(), bench.shown()["state"].clone()),
                (1, json!(state)),
                "{line}"
            );
            assert!(!bench.shown().to_string().contains("ada"));
        }
        let bench = Bench::switched_on();
        bench.end(); // without a word
        assert_eq!(bench.shown()["state"], "failed");
    }

    const HELD: &str = "this machine is on hold: a program that the model wrote from xjob-0123456789abcdef may still be running, so the experimental worker starts nothing, also after a restart. Check and end PID 54321, 54322 first. Then end the hold with: infergrade experimental-worker --clear-hold --state /Users/ada";

    #[tokio::test]
    async fn a_hold_stands_until_a_person_ends_it() {
        let bench = Bench::switched_on();
        bench.hear("job xjob-0123456789abcdef: capability-index, tier quick, model m");
        bench.hear(HELD);
        assert_eq!(bench.shown()["state"], "hold");
        // While the worker is still ending, nothing can be ended.
        assert!(clear_hold(bench.keeper, vec![54321, 54322]).await.is_err());
        bench.end();
        bench.state().look();
        assert_eq!(
            (bench.starts(), bench.shown()["hold"].clone()),
            (1, json!({"pids": [54321, 54322]}))
        );
        // Not by switching it off either, and not for other programs than the person saw.
        bench.change(false).unwrap();
        assert_eq!(bench.shown()["state"], "hold");
        assert!(clear_hold(bench.keeper, vec![54321]).await.is_err());
        assert_eq!(bench.starts(), 1);
        // Switched on again, the worker says it again.
        bench.change(true).unwrap();
        bench.hear(&format!("error: {HELD}"));
        bench.end();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (2, json!("hold"))
        );
        assert!(!bench.shown().to_string().contains("ada"));

        // The command fails: the hold stands.
        let clearing = tokio::spawn(clear_hold(bench.keeper, vec![54321, 54322]));
        bench.until(|bench| bench.starts() == 3).await;
        let (words, token) = bench.seen.lock().unwrap().started[2].clone();
        let state = bench.home.join("index-worker/runner_one");
        assert_eq!(
            words,
            [
                "experimental-worker",
                "--clear-hold",
                "--state",
                state.to_str().unwrap()
            ]
        );
        assert_eq!(token, None);
        assert!(clear_hold(bench.keeper, vec![54321, 54322]).await.is_err()); // one at a time
        bench.terminate(2).await;
        assert!(clearing.await.unwrap().is_err());
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (3, json!("hold"))
        );

        // It works: the worker takes runs again.
        let clearing = tokio::spawn(clear_hold(bench.keeper, vec![54321, 54322]));
        bench.until(|bench| bench.starts() == 4).await;
        bench.terminate(0).await;
        clearing.await.unwrap().unwrap();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (5, json!("waiting"))
        );
    }

    #[test]
    fn a_missing_drive_is_no_empty_folder() {
        let bench = Bench::switched_on();
        assert!(bench.shown()["folder"]["free_bytes"]
            .as_u64()
            .is_none_or(|free| free > 0));
        // The folder is there under its name, but on another drive than the chosen one.
        let elsewhere = bench.home.join("not-mounted");
        bench.state().settings.folder.as_mut().unwrap().drive = elsewhere;
        assert_eq!(bench.shown()["folder"]["missing"], "drive");
        assert_eq!(bench.shown()["folder"]["free_bytes"], Value::Null);
        bench.state().look();
        assert_eq!(bench.interrupts(), [0; 0]); // it can be away for a moment
        bench.state().look();
        assert_eq!(bench.interrupts(), [101]);
        bench.end();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (1, json!("drive_missing"))
        );
        bench.state().look();
        assert_eq!(bench.starts(), 1);
        // The drive is back.
        let back = Place::choose(&bench.models()).unwrap();
        bench.state().settings.folder = Some(back);
        bench.state().look();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (2, json!("waiting"))
        );
        // The drive is there, and somebody moved the folder away. Nothing makes a new one.
        fs::remove_dir(bench.models()).unwrap();
        assert_eq!(bench.shown()["folder"]["missing"], "folder");
        bench.state().look();
        bench.state().look();
        bench.end();
        assert_eq!(bench.shown()["state"], "folder_missing");
        assert!(!Path::new(&bench.models()).exists());
    }

    #[tokio::test]
    async fn a_change_of_the_pairing_waits_for_the_worker_and_the_next_one_has_the_new_identity() {
        let bench = Bench::switched_on();
        let asked = Quiet::ask(bench.keeper).unwrap();
        assert_eq!(bench.interrupts(), [101]);
        bench.state().start();
        assert_eq!(bench.starts(), 1);
        // It does not end in time: the pairing is not changed, and the worker is still on record.
        assert!(asked.wait(Duration::from_millis(1)).await.is_err());
        assert_eq!(bench.pid(), 101);
        let asked = Quiet::ask(bench.keeper).unwrap();
        bench.terminate(130).await;
        let quiet = asked.wait(Duration::from_secs(5)).await.unwrap();
        bench.state().look();
        assert_eq!(bench.starts(), 1);
        bench.seen.lock().unwrap().runner = Some("runner_two");
        drop(quiet);
        bench.until(|bench| bench.starts() == 2).await;
        let words = bench.seen.lock().unwrap().started[1].0.clone();
        assert!(words.iter().any(|word| word.ends_with("runner_two")));
        // Disconnected: nothing starts until there is a pairing.
        let quiet = Quiet::ask(bench.keeper).unwrap();
        bench.terminate(130).await;
        let quiet = quiet.wait(Duration::from_secs(5)).await.unwrap();
        bench.seen.lock().unwrap().runner = None;
        drop(quiet);
        bench
            .until(|bench| bench.shown()["state"] == "not_paired")
            .await;
        assert_eq!(bench.starts(), 2);
    }

    #[test]
    fn nothing_starts_where_it_cannot_run() {
        let bench = Bench::new();
        bench.seen.lock().unwrap().unsupported = true;
        bench.change(true).unwrap();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (0, json!("unsupported"))
        );
        bench.seen.lock().unwrap().unsupported = false;
        bench.seen.lock().unwrap().refuses = Some("A private benchmark is active.");
        bench.state().start();
        assert_eq!(
            (bench.starts(), bench.shown()["busy"].clone()),
            (0, json!("A private benchmark is active."))
        );
        bench.seen.lock().unwrap().refuses = None;
        bench.seen.lock().unwrap().runner = Some("../elsewhere");
        bench.state().start();
        assert_eq!(
            (bench.starts(), bench.shown()["state"].clone()),
            (0, json!("not_paired"))
        );
    }
}
