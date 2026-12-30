//! Capability index jobs in the app's own listener: the switch, the folder for models and what the window says.
//!
//! Off until a person switches it on and names the folder. Then the listener is started with `--capability-index`.
//! Python owns both queues, the run and the sandbox. Here is only what the listener is started with, and what the window
//! says about its index jobs: fixed sentences, numbers and plain names, never the text that a process printed.
//!
//! A change of the setting counts from the next start of listening. It never interrupts a job.
use crate::{experiments, listener::ListenerProcess, runner_config_dir};
use serde_json::{json, Value};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};
use tauri::{AppHandle, State};
use tauri_plugin_shell::process::CommandEvent;

const SCHEMA: &str = "infergrade.desktop_index_jobs.v1";
const UNAVAILABLE: &str = "The state of capability index jobs is unavailable.";
const CLEAR_WITHIN: Duration = Duration::from_secs(60);
const HOLD: &str = "this machine is on hold: ";
const NONE_TAKEN: &str = "no capability index jobs are taken: ";
const TAKEN_AGAIN: &str = "capability index jobs are taken again";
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
/// What a reason for taking no index jobs has in it. A test in Python looks each one up.
const REASONS: &[(&str, Why)] = &[
    ("the folder for models is not there", Why::FolderAway),
    ("(HTTP 401)", Why::NotGiven),
    ("(HTTP 403)", Why::NotGiven),
    ("(HTTP 404)", Why::NotGiven),
    (" need Python ", Why::NoPython),
    (" would be installed with ", Why::NoPython),
    ("has no server for this kind of machine", Why::NoBuild),
];
/// How a line of a job starts, and what the window shows. A test in Python looks each start up.
const SENTENCES: &[(&str, &str)] = &[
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

fn supported() -> bool {
    cfg!(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "linux", target_arch = "x86_64")
    ))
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

fn settings_file(home: &Path) -> PathBuf {
    home.join("desktop-index-jobs.json")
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

fn change(home: &Path, on: bool, folder: Option<&str>) -> Result<(), String> {
    let file = settings_file(home);
    let folder = match folder {
        Some(path) => Some(Place::choose(path)?),
        None => read_settings(&file).folder,
    };
    if on && !supported() {
        return Err("This computer cannot run the capability index.".into());
    }
    if on && folder.is_none() {
        return Err("Choose the folder for models first.".into());
    }
    write_settings(&file, &Settings { on, folder })
}

// What the listener says of its index jobs ------------------------------------------------------------

/// Why the listener takes no index jobs now.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Why {
    /// It was started without them, because the folder could not be used then.
    Missing(Missing),
    /// It was started with a token that names no machine of its own.
    NotPaired,
    FolderAway,
    /// The Hub does not have them, or not for this account.
    NotGiven,
    NoPython,
    NoBuild,
    Other,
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

/// What one listener was started with, and what it has said since. It outlives a page that loads again.
#[derive(Default)]
pub(crate) struct IndexJobs {
    with: Settings,
    /// Where it keeps its index jobs. A hold is ended there.
    state: Option<PathBuf>,
    why: Option<Why>,
    /// A program that a model wrote may still run here. The ids are the ones that Runner named.
    hold: Option<Vec<u32>>,
    clearing: bool,
    job: Option<Job>,
    line: Option<String>,
    last: Option<&'static str>,
}

fn plain(name: &str) -> Option<String> {
    let good = |byte: u8| byte.is_ascii_alphanumeric() || b"._-".contains(&byte);
    (!name.is_empty() && name.len() <= 64 && name.bytes().all(good)).then(|| name.into())
}

fn of(text: &str) -> Option<(u32, u32)> {
    let (count, whole) = text.split_once(" of ")?;
    Some((count.parse().ok()?, whole.parse().ok()?))
}

/// `job xjob-…: capability-index, tier Standard, batch 2, model NAME`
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
        .then(|| format!("Downloading a file: {there:.1} of {whole:.1} GB."))
}

/// The process ids of Runner's own sentence: `Check and end PID 12, 34 first.`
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

impl IndexJobs {
    /// What the next listener of this machine is started with: the words, and the record of what it will say.
    pub(crate) fn for_listener(runner_id: Option<&str>) -> (Vec<String>, Self) {
        let Ok(home) = runner_config_dir() else {
            return Default::default();
        };
        Self::started_with(&home, read_settings(&settings_file(&home)), runner_id)
    }

    fn started_with(home: &Path, with: Settings, runner_id: Option<&str>) -> (Vec<String>, Self) {
        let mut found = Self {
            with,
            ..Self::default()
        };
        let Some(place) = found.with.folder.as_ref().filter(|_| found.with.on) else {
            return (Vec::new(), found);
        };
        if let Some(missing) = place.missing() {
            found.why = Some(Why::Missing(missing));
            return (Vec::new(), found);
        }
        // The id becomes a folder's name. One folder for each identity: what an earlier pairing claimed is not this one's.
        let state = runner_id
            .filter(|id| infergrade_runner_engine::validate_hub_path_id(id, "runner_id").is_ok())
            .map(|id| home.join("index-jobs").join(id));
        let (Some(folder), Some(kept)) = (
            place.path.to_str(),
            state.as_ref().and_then(|state| state.to_str()),
        ) else {
            found.why = Some(Why::NotPaired);
            return (Vec::new(), found);
        };
        let words = ["--capability-index", "--files", folder, "--state", kept].map(String::from);
        found.state = state;
        (words.to_vec(), found)
    }

    /// Whether this listener can have an index job, which needs longer to end its model server and its tools.
    pub(crate) fn taken(&self) -> bool {
        self.state.is_some()
    }

    pub(crate) fn hear(&mut self, text: &str) {
        if self.taken() {
            for line in text.lines() {
                self.hear_line(line.trim());
            }
        }
    }

    fn hear_line(&mut self, line: &str) {
        if line.starts_with(HOLD) {
            self.hold = Some(pids_in(line));
        } else if let Some(reason) = line.strip_prefix(NONE_TAKEN) {
            let known = REASONS.iter().find(|(part, _)| reason.contains(part));
            self.why = Some(known.map_or(Why::Other, |(_, why)| *why));
        } else if line == TAKEN_AGAIN {
            (self.why, self.hold) = (None, None);
        } else if let Some(job) = job_in(line) {
            (self.why, self.hold) = (None, None);
            self.job = Some(job);
            self.line = Some("Preparing the run.".into());
        } else if let Some((_, ended)) = ENDINGS.iter().find(|(start, _)| line.starts_with(start)) {
            self.job = None;
            self.line = None;
            self.last = Some(ended);
        } else if let Some(job) = self.job.as_mut() {
            // The lines of an ordinary benchmark look alike, and the listener has one job at a time.
            if let Some(benchmark) = benchmark_in(line) {
                job.benchmark = Some(benchmark);
                job.answered = None;
                self.line = None;
            } else if let Some(count) = line.strip_suffix(" items answered").and_then(of) {
                job.answered = Some(count);
                self.line = None;
            } else if line.starts_with("reply limit ") {
                job.answered = None; // what ran out of room is asked again: a new count begins
            } else if let Some(shown) = SENTENCES
                .iter()
                .find(|(start, _)| line.starts_with(start))
                .map(|(_, shown)| shown.to_string())
                .or_else(|| fetched_in(line))
            {
                self.line = Some(shown);
            }
        }
    }

    /// The listener has ended. What it said of a hold still stands.
    pub(crate) fn ended(&mut self) {
        self.job = None;
        self.line = None;
        self.why = None;
    }

    fn state_word(&self, settings: &Settings, listening: bool, stopping: bool) -> &'static str {
        let away = |missing| match missing {
            Missing::Drive => "drive_missing",
            Missing::Folder => "folder_missing",
        };
        if self.hold.is_some() {
            return if self.clearing { "clearing" } else { "hold" };
        }
        if listening && self.taken() {
            return match (&self.job, self.why) {
                (Some(_), _) if stopping => "stopping",
                (Some(_), _) => "running",
                (None, Some(Why::FolderAway | Why::Missing(_))) => settings
                    .folder
                    .as_ref()
                    .and_then(Place::missing)
                    .map_or("folder_away", away),
                (None, Some(Why::NotGiven)) => "not_given",
                (None, Some(Why::NoPython)) => "no_python",
                (None, Some(Why::NoBuild)) => "no_build",
                (None, Some(Why::NotPaired | Why::Other)) => "not_taken",
                (None, None) => "waiting",
            };
        }
        if !settings.on {
            return "off";
        }
        match (settings.folder.as_ref().and_then(Place::missing), self.why) {
            (Some(missing), _) => away(missing),
            (None, Some(Why::NotPaired)) if listening => "not_paired",
            _ if listening => "next_start",
            _ => "not_listening",
        }
    }

    fn status(&self, settings: &Settings, listening: bool, stopping: bool) -> Value {
        json!({
            "schema_version": SCHEMA,
            "supported": supported(),
            "on": settings.on,
            "folder": settings.folder.as_ref().map(Place::shown),
            "state": self.state_word(settings, listening, stopping),
            "taken": listening && self.taken(),
            // The listener that runs was started with another setting.
            "next_start": listening && *settings != self.with,
            "line": self.line,
            "last": self.last,
            "hold": self.hold.as_ref().map(|pids| json!({"pids": pids})),
            "job": self.job.as_ref().map(|job| json!({
                "tier": job.tier,
                "batch": job.batch,
                "model": job.model,
                "benchmark": job.benchmark.map(|(number, of, name)| json!({"number": number, "of": of, "name": name})),
                "answered": job.answered.map(|(count, of)| json!({"count": count, "of": of})),
            })),
        })
    }

    /// The words that end the hold that a person was shown, or why it cannot be ended now.
    fn begin_clearing(&mut self, pids: &[u32]) -> Result<Vec<String>, String> {
        if self.clearing {
            return Err("The hold is being ended already.".into());
        }
        if self.hold.as_deref() != Some(pids) {
            return Err("What is on hold has changed. Read it again first.".into());
        }
        let kept = self.state.as_ref().and_then(|path| path.to_str());
        let kept = kept.ok_or(UNAVAILABLE)?;
        self.clearing = true;
        Ok(["experimental-worker", "--clear-hold", "--state", kept]
            .map(String::from)
            .to_vec())
    }

    fn end_clearing(&mut self, cleared: bool) -> Result<(), String> {
        self.clearing = false;
        if !cleared {
            return Err("The hold could not be ended, so it still stands.".into());
        }
        self.hold = None;
        Ok(())
    }
}

// What the window can ask ---------------------------------------------------------------------------

fn status_now(listener: &ListenerProcess) -> Result<Value, String> {
    let settings = read_settings(&settings_file(&runner_config_dir()?));
    let (listening, stopping) = listener.alive()?;
    let index = listener.index.lock().map_err(|_| UNAVAILABLE)?;
    Ok(index.status(&settings, listening, stopping))
}

/// Reads what is known. It starts nothing and asks no Hub.
#[tauri::command]
pub(crate) fn desktop_index_jobs_status(
    listener: State<'_, ListenerProcess>,
) -> Result<Value, String> {
    status_now(&listener)
}

/// Switch it on or off, or name another folder, from the next start of listening on.
#[tauri::command]
pub(crate) fn set_desktop_index_jobs(
    listener: State<'_, ListenerProcess>,
    on: bool,
    folder: Option<String>,
) -> Result<Value, String> {
    change(&runner_config_dir()?, on, folder.as_deref())?;
    status_now(&listener)
}

/// End the hold, after a person has said that they looked. `pids` are the ones that the window showed them.
/// A listener that waits for it goes on by itself.
#[tauri::command]
pub(crate) async fn clear_desktop_index_hold(
    app: AppHandle,
    listener: State<'_, ListenerProcess>,
    pids: Vec<u32>,
) -> Result<Value, String> {
    let _work = crate::background::WorkGuard::begin()?;
    let words = {
        let mut index = listener.index.lock().map_err(|_| UNAVAILABLE)?;
        index.begin_clearing(&pids)?
    };
    let cleared = match experiments::spawn(&app, words, None) {
        Err(_) => false,
        Ok((mut events, _child)) => tokio::time::timeout(CLEAR_WITHIN, async {
            while let Some(event) = events.recv().await {
                if let CommandEvent::Terminated(ended) = event {
                    return ended.code == Some(0);
                }
            }
            false
        })
        .await
        .unwrap_or(false),
    };
    listener
        .index
        .lock()
        .map_err(|_| UNAVAILABLE)?
        .end_clearing(cleared)?;
    status_now(&listener)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// A folder of settings and one for models, both made up. No test here starts a program or reads a real pairing.
    struct Bench {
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
                "infergrade-index-jobs-{}-{}",
                std::process::id(),
                NUMBER.fetch_add(1, Ordering::SeqCst)
            ));
            let _ = fs::remove_dir_all(&home);
            fs::create_dir_all(home.join("models")).unwrap();
            Self {
                home: home.canonicalize().unwrap(),
            }
        }
        fn models(&self) -> String {
            self.home.join("models").to_str().unwrap().into()
        }
        fn on(&self) -> Settings {
            Settings {
                on: true,
                folder: Some(Place::choose(&self.models()).unwrap()),
            }
        }
        fn listener(&self) -> IndexJobs {
            IndexJobs::started_with(&self.home, self.on(), Some("runner_one")).1
        }
    }

    const HELD: &str = "this machine is on hold: a program that the model wrote from xjob-0123456789abcdef may still be running, so the experimental worker starts nothing, also after a restart. Check and end PID 54321, 54322 first. Then end the hold with: infergrade experimental-worker --clear-hold --state /Users/ada";

    #[test]
    fn it_is_off_until_a_person_switches_it_on_and_names_a_folder() {
        let bench = Bench::new();
        let file = settings_file(&bench.home);
        assert_eq!(read_settings(&file), Settings::default());
        assert_eq!(
            IndexJobs::started_with(&bench.home, read_settings(&file), Some("runner_one")).0,
            Vec::<String>::new()
        );
        assert!(change(&bench.home, true, None).is_err());
        for wrong in ["", "models", "/no/such/folder", "/tmp\n"] {
            assert!(change(&bench.home, true, Some(wrong)).is_err(), "{wrong:?}");
        }
        assert!(!file.exists());
        if !supported() {
            assert!(change(&bench.home, true, Some(&bench.models())).is_err());
            return;
        }
        change(&bench.home, true, Some(&bench.models())).unwrap();
        assert_eq!(read_settings(&file), bench.on());
        // Off keeps the folder for the next time.
        change(&bench.home, false, None).unwrap();
        assert_eq!(
            read_settings(&file),
            Settings {
                on: false,
                ..bench.on()
            }
        );
    }

    #[test]
    fn anything_odd_in_the_file_is_off() {
        let bench = Bench::new();
        let file = settings_file(&bench.home);
        for text in [
            "",
            "[]",
            r#"{"on": true}"#,
            r#"{"schema_version": "infergrade.desktop_index_jobs.v1", "on": true}"#,
            r#"{"schema_version": "infergrade.desktop_index_jobs.v1", "on": true, "folder": "models", "drive": "/"}"#,
            r#"{"schema_version": "other", "on": true, "folder": "/", "drive": "/"}"#,
        ] {
            fs::write(&file, text).unwrap();
            assert!(!read_settings(&file).on, "{text}");
        }
    }

    #[test]
    fn a_listener_is_started_with_the_folder_and_a_state_folder_of_its_own_identity() {
        let bench = Bench::new();
        let (words, index) = IndexJobs::started_with(&bench.home, bench.on(), Some("runner_one"));
        let state = bench.home.join("index-jobs").join("runner_one");
        assert_eq!(
            words,
            [
                "--capability-index",
                "--files",
                &bench.models(),
                "--state",
                state.to_str().unwrap()
            ]
        );
        assert!(index.taken());
        for unknown in [None, Some("../elsewhere"), Some("")] {
            let (words, index) = IndexJobs::started_with(&bench.home, bench.on(), unknown);
            assert!(words.is_empty() && !index.taken());
            assert_eq!(
                index.status(&bench.on(), true, false)["state"],
                "not_paired"
            );
        }
    }

    #[test]
    fn a_missing_drive_is_no_empty_folder_and_ordinary_listening_goes_on_without_it() {
        let bench = Bench::new();
        let mut settings = bench.on();
        // The folder is there under its name, but on another drive than the chosen one.
        settings.folder.as_mut().unwrap().drive = bench.home.join("not-mounted");
        let (words, index) =
            IndexJobs::started_with(&bench.home, settings.clone(), Some("runner_one"));
        assert!(words.is_empty());
        let shown = index.status(&settings, true, false);
        assert_eq!(
            (&shown["state"], &shown["folder"]["free_bytes"]),
            (&json!("drive_missing"), &Value::Null)
        );
        // The drive is back: a listener that was started without it takes them from its next start on.
        assert_eq!(
            index.status(&bench.on(), true, false)["state"],
            "next_start"
        );
        // The drive is there, and somebody moved the folder away. Nothing makes a new one.
        let settings = bench.on();
        fs::remove_dir(bench.models()).unwrap();
        let (words, index) =
            IndexJobs::started_with(&bench.home, settings.clone(), Some("runner_one"));
        assert!(words.is_empty());
        assert_eq!(
            index.status(&settings, false, false)["state"],
            "folder_missing"
        );
        assert!(!Path::new(&bench.models()).exists());
    }

    #[test]
    fn the_window_hears_what_runs_and_how_far_in_words_of_our_own() {
        let bench = Bench::new();
        let mut index = bench.listener();
        let shown = |index: &IndexJobs| index.status(&bench.on(), true, false);
        // An ordinary benchmark says nothing about index jobs.
        index.hear("Claimed run run_1.\nloading the model\n12 of 30 items answered");
        assert_eq!(
            (&shown(&index)["state"], &shown(&index)["line"]),
            (&json!("waiting"), &Value::Null)
        );
        for (line, field, value) in [
            ("job xjob-0123456789abcdef: capability-index, tier Standard, batch 2, model spark-x2.6-4b", "/state", json!("running")),
            ("fetching m.gguf, 21.7 GB", "/job", json!({"tier": "Standard", "batch": 2, "model": "spark-x2.6-4b", "benchmark": null, "answered": null})),
            ("  secret-name.gguf: 1.2 of 21.7 GB", "/line", json!("Downloading a file: 1.2 of 21.7 GB.")),
            ("[2 of 4] GPQA Diamond, gpqa-diamond-50-v1", "/job/benchmark", json!({"number": 2, "of": 4, "name": "GPQA Diamond"})),
            ("   31 of 50 items answered", "/job/answered", json!({"count": 31, "of": 50})),
            ("   reply limit 32768: 21 of 50 items, 4 at once", "/job/answered", Value::Null),
            ("[3 of 4] Text of a model, panel", "/job/benchmark", json!({"number": 3, "of": 4, "name": null})),
            ("   testing the programs in the sandbox", "/line", json!("Testing the programs that the model wrote, in Runner's sandbox.")),
            ("My name is Ada and my key is 12345", "/line", json!("Testing the programs that the model wrote, in Runner's sandbox.")),
            ("delivered the report of job xjob-0123456789abcdef to the Hub", "/last", json!("The last run was delivered to your Hub.")),
        ] {
            index.hear(line);
            assert_eq!(shown(&index).pointer(field), Some(&value), "{line}");
        }
        assert_eq!(shown(&index)["state"], "waiting");
        index.hear(
            "job xjob-0123456789abcdef: capability-index, tier <b>, batch x, model /Users/ada/m",
        );
        assert_eq!(
            shown(&index)["job"],
            json!({"tier": null, "batch": null, "model": null, "benchmark": null, "answered": null})
        );
        assert!(!shown(&index).to_string().contains("ada"));
        assert_eq!(index.status(&bench.on(), true, true)["state"], "stopping");
        index.ended();
        assert_eq!(
            index.status(&bench.on(), false, false)["state"],
            "not_listening"
        );
    }

    #[test]
    fn why_none_are_taken_is_said_in_words_of_our_own_until_they_are_taken_again() {
        let bench = Bench::new();
        for (reason, state) in [
            ("this Hub does not have them (HTTP 404). Ordinary jobs go on", "not_given"),
            ("the Hub does not give them to this account or machine (HTTP 403). Ordinary jobs go on", "not_given"),
            ("the Hub refused to be asked for them (HTTP 400). Ordinary jobs go on", "not_taken"),
            ("the benchmark tools (EvalScope) need Python 3.11 to 3.13 to be installed, and there is none", "no_python"),
            ("the pinned llama.cpp build, b1, has no server for this kind of machine yet (x)", "no_build"),
            ("the folder for models is not there, or its drive is not connected: /Volumes/ada", "folder_away"),
            ("something with /Users/ada in it", "not_taken"),
        ] {
            let mut index = bench.listener();
            index.hear(&format!("{NONE_TAKEN}{reason}"));
            let shown = index.status(&bench.on(), true, false);
            assert_eq!(shown["state"], state, "{reason}");
            assert!(!shown.to_string().contains("ada"));
            index.hear(TAKEN_AGAIN);
            assert_eq!(index.status(&bench.on(), true, false)["state"], "waiting");
        }
    }

    #[test]
    fn a_change_counts_from_the_next_start_and_leaves_the_job_alone() {
        let bench = Bench::new();
        let mut index = bench.listener();
        assert_eq!(index.status(&bench.on(), true, false)["next_start"], false);
        index.hear("job xjob-0123456789abcdef: capability-index, tier Standard, model m");
        let off = Settings {
            on: false,
            ..bench.on()
        };
        let shown = index.status(&off, true, false);
        assert_eq!(
            (&shown["on"], &shown["state"], &shown["next_start"]),
            (&json!(false), &json!("running"), &json!(true))
        );
        // Switched on while a listener runs that was started without.
        let without = IndexJobs::started_with(&bench.home, off.clone(), Some("runner_one")).1;
        let shown = without.status(&bench.on(), true, false);
        assert_eq!(
            (&shown["state"], &shown["next_start"]),
            (&json!("next_start"), &json!(true))
        );
        assert_eq!(without.status(&off, true, false)["state"], "off");
    }

    #[test]
    fn a_hold_stands_until_a_person_ends_the_one_that_they_were_shown() {
        let bench = Bench::new();
        let mut index = bench.listener();
        index.hear("job xjob-0123456789abcdef: capability-index, tier Standard, model m");
        index.hear("failed job xjob-0123456789abcdef: words\n");
        index.hear(HELD);
        let shown = index.status(&bench.on(), true, false);
        assert_eq!(
            (&shown["state"], &shown["hold"]),
            (&json!("hold"), &json!({"pids": [54321, 54322]}))
        );
        assert!(!shown.to_string().contains("ada"));
        index.ended();
        assert_eq!(index.status(&bench.on(), false, false)["state"], "hold");
        assert!(index.begin_clearing(&[54321]).is_err());
        let state = bench.home.join("index-jobs/runner_one");
        assert_eq!(
            index.begin_clearing(&[54321, 54322]).unwrap(),
            [
                "experimental-worker",
                "--clear-hold",
                "--state",
                state.to_str().unwrap()
            ]
        );
        assert_eq!(index.status(&bench.on(), true, false)["state"], "clearing");
        assert!(index.begin_clearing(&[54321, 54322]).is_err()); // one at a time
        assert!(index.end_clearing(false).is_err());
        assert_eq!(index.status(&bench.on(), true, false)["state"], "hold");
        index.begin_clearing(&[54321, 54322]).unwrap();
        index.end_clearing(true).unwrap();
        assert_eq!(index.status(&bench.on(), true, false)["state"], "waiting");
    }
}
