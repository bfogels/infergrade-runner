//! Capability index jobs in the app's own listener: the folder for models, and what the window says.
//!
//! A machine that listens takes them. Python owns both queues, the run and the sandbox. Here is only what the listener is
//! started with, and what the window says about its index jobs: fixed sentences, numbers and plain names, never the text
//! that a process printed.
//!
//! Another folder counts from the next start of listening. It never interrupts a job.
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
const HOLD_CHANGED: &str =
    "What is on hold has changed, so nothing was ended. Check what is named here now.";
const UNAVAILABLE: &str = "The state of capability index jobs is unavailable.";
const CLEAR_WITHIN: Duration = Duration::from_secs(60);
const SAID_BYTES: usize = 64 * 1024;
const HOLD: &str = "this machine is on hold: ";
const NONE_TAKEN: &str = "no capability index jobs are taken: ";
/// For a listener that takes ordinary jobs only.
const WITHOUT: &str = "--no-capability-index";
const TAKEN_AGAIN: &str = "capability index jobs are taken again";
/// The first answer of the Hub to this listener. Until then nobody knows whether this account has them.
const TAKEN: &str = "the Hub gives capability index jobs to this machine";
/// In the line of a job that went back because of it.
const FOLDER_GONE: &str = "the folder for models is gone";
const HOLD_ENDED: &str = "the hold has ended: benchmarks are taken again";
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

/// The folder for models and servers that a person chose, and the drive that it was on then. Without one Runner uses its own.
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

/// Runner's own folder, the same that the command line uses. It is made when the first job needs it.
fn own_folder() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".cache/infergrade/capability-index"))
        .ok_or_else(|| UNAVAILABLE.into())
}

/// What the window shows of Runner's own folder. There is room where it will be made, also before it is there.
fn own_folder_shown(path: &Path) -> Value {
    json!({
        "path": path.to_str(),
        "drive": null,
        "missing": null,
        "free_bytes": path.ancestors().find(|above| above.is_dir()).and_then(free_bytes),
    })
}

fn settings_file(home: &Path) -> PathBuf {
    home.join("desktop-index-jobs.json")
}

/// The folder that a person chose. Anything but a whole setting that this version wrote is none.
fn read_folder(file: &Path) -> Option<Place> {
    if fs::metadata(file).ok()?.len() > 16 * 1024 {
        return None;
    }
    let found: Value = serde_json::from_slice(&fs::read(file).ok()?).ok()?;
    let path = |name: &str| {
        found[name]
            .as_str()
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    (found["schema_version"] == SCHEMA)
        .then(|| path("folder").zip(path("drive")))
        .flatten()
        .map(|(path, drive)| Place { path, drive })
}

fn write_folder(file: &Path, place: &Place) -> Result<(), String> {
    let text = json!({
        "schema_version": SCHEMA,
        "folder": place.path.to_str(),
        "drive": place.drive.to_str(),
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
        "The folder could not be saved, so nothing was changed.".into()
    })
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

/// A program that a model wrote may still run here.
#[derive(Clone, Debug, PartialEq)]
struct Hold {
    /// The processes that Runner named.
    pids: Vec<u32>,
    /// Runner's name for exactly these records. Without one there is nothing to end yet: no disk has taken the hold.
    name: Option<String>,
}

/// What one listener was started with, and what it has said since. It outlives a page that loads again.
#[derive(Default)]
pub(crate) struct IndexJobs {
    chosen: Option<Place>,
    /// Whether it takes index jobs.
    taken: bool,
    /// Whether the Hub has said that it gives them to this machine.
    given: bool,
    /// Where they are kept, also while it takes none. A hold is looked for and ended there.
    state: Option<PathBuf>,
    why: Option<Why>,
    hold: Option<Hold>,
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

/// What a fetched file is called in the window: a model by its file's name, which holds the model's, and the server by what it is.
fn file_word(name: &str) -> String {
    let good = |byte: u8| byte.is_ascii_alphanumeric() || b"._-".contains(&byte);
    if name.ends_with(".tar.gz") {
        "llama.cpp".into()
    } else if !name.is_empty() && name.len() <= 200 && name.bytes().all(good) {
        name.into()
    } else {
        "a file".into()
    }
}

/// `fetching NAME, 21.7 GB`, before the first byte.
fn fetching_in(line: &str) -> Option<String> {
    let (name, size) = line
        .strip_prefix("fetching ")?
        .strip_suffix(" GB")?
        .rsplit_once(", ")?;
    let size: f64 = size.parse().ok()?;
    let word = file_word(name);
    // A small file is said as 0.0 GB.
    Some(if (0.05..1e6).contains(&size) {
        format!("Downloading {word}, {size:.1} GB.")
    } else {
        format!("Downloading {word}.")
    })
}

/// `  NAME: 1.2 of 21.7 GB`, of a file that is fetched.
fn fetched_in(line: &str) -> Option<String> {
    let (name, sizes) = line.strip_suffix(" GB")?.rsplit_once(": ")?;
    let (there, whole) = sizes.split_once(" of ")?;
    let (there, whole): (f64, f64) = (there.parse().ok()?, whole.parse().ok()?);
    (0.0..1e6).contains(&whole).then(|| {
        format!(
            "Downloading {}: {there:.1} of {whole:.1} GB.",
            file_word(name)
        )
    })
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

/// Runner's name for what is on hold: `--clear-hold 0123456789abcdef --state …`
fn hold_name_in(line: &str) -> Option<String> {
    let (_, rest) = line.split_once("--clear-hold ")?;
    let (name, _) = rest.split_once(" --state ")?;
    let good = name.len() == 16 && name.bytes().all(|byte| byte.is_ascii_hexdigit());
    good.then(|| name.into())
}

impl IndexJobs {
    /// What the next listener of this machine is started with: the words, and the record of what it will say.
    pub(crate) fn for_listener(runner_id: Option<&str>) -> (Vec<String>, Self) {
        match runner_config_dir() {
            Ok(home) if supported() => {
                Self::started_with(&home, read_folder(&settings_file(&home)), runner_id)
            }
            _ => (vec![WITHOUT.into()], Self::default()),
        }
    }

    fn started_with(
        home: &Path,
        chosen: Option<Place>,
        runner_id: Option<&str>,
    ) -> (Vec<String>, Self) {
        let mut found = Self {
            chosen,
            ..Self::default()
        };
        // The id becomes a folder's name. One folder for each identity: what an earlier pairing claimed is not this one's.
        let state = runner_id
            .filter(|id| infergrade_runner_engine::validate_hub_path_id(id, "runner_id").is_ok())
            .map(|id| home.join("index-jobs").join(id));
        let Some(kept) = state.as_ref().and_then(|state| state.to_str()) else {
            found.why = Some(Why::NotPaired);
            return (vec![WITHOUT.into()], found);
        };
        // The listener looks for a hold there in any case: it stands whatever became of the folder for models.
        let mut words = vec!["--state".to_string(), kept.into()];
        match &found.chosen {
            // Runner's own folder is Runner's to name and to make. One that a person chose is never made.
            None => found.taken = true,
            Some(place) => match (place.missing(), place.path.to_str()) {
                (None, Some(folder)) => {
                    found.taken = true;
                    words.extend(["--files".into(), folder.into()]);
                }
                (missing, _) => {
                    found.why = Some(Why::Missing(missing.unwrap_or(Missing::Folder)));
                    words.push(WITHOUT.into());
                }
            },
        }
        found.state = state;
        (words, found)
    }

    /// Whether an index job is running. It needs longer than another one to end its model server and its tools.
    pub(crate) fn running(&self) -> bool {
        self.job.is_some()
    }

    pub(crate) fn hear(&mut self, text: &str) {
        for line in text.lines() {
            self.hear_line(line.trim());
        }
    }

    pub(crate) fn hear_line(&mut self, line: &str) {
        if line.starts_with(HOLD) {
            self.hold = Some(Hold {
                pids: pids_in(line),
                name: hold_name_in(line),
            });
        } else if line == HOLD_ENDED {
            self.hold = None;
        } else if let Some(reason) = line.strip_prefix(NONE_TAKEN) {
            let known = REASONS.iter().find(|(part, _)| reason.contains(part));
            self.why = Some(known.map_or(Why::Other, |(_, why)| *why));
        } else if line == TAKEN_AGAIN || line == TAKEN {
            self.why = None;
            self.given = true;
        } else if let Some(job) = job_in(line) {
            (self.why, self.hold) = (None, None);
            self.given = true;
            self.job = Some(job);
            self.line = Some("Preparing the run.".into());
        } else if let Some((_, ended)) = ENDINGS.iter().find(|(start, _)| line.starts_with(start)) {
            self.job = None;
            self.line = None;
            self.last = Some(if line.contains(FOLDER_GONE) {
                "The folder for models went away during the last run, so the run went back to the queue."
            } else {
                ended
            });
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
                .or_else(|| fetching_in(line))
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
        self.given = false;
    }

    fn state_word(&self, chosen: Option<&Place>, listening: bool, stopping: bool) -> &'static str {
        let away = |missing| match missing {
            Missing::Drive => "drive_missing",
            Missing::Folder => "folder_missing",
        };
        if self.hold.is_some() {
            return if self.clearing { "clearing" } else { "hold" };
        }
        if listening && self.taken {
            return match (&self.job, self.why) {
                (Some(_), _) if stopping => "stopping",
                (Some(_), _) => "running",
                (None, Some(Why::FolderAway | Why::Missing(_))) => {
                    chosen.and_then(Place::missing).map_or("folder_away", away)
                }
                (None, Some(Why::NotGiven)) => "not_given",
                (None, Some(Why::NoPython)) => "no_python",
                (None, Some(Why::NoBuild)) => "no_build",
                (None, Some(Why::NotPaired | Why::Other)) => "not_taken",
                (None, None) if self.given => "waiting",
                (None, None) => "asking",
            };
        }
        match (chosen.and_then(Place::missing), self.why) {
            (Some(missing), _) => away(missing),
            (None, Some(Why::NotPaired)) if listening => "not_paired",
            _ if listening => "next_start",
            _ => "not_listening",
        }
    }

    fn status(&self, own: &Path, chosen: Option<&Place>, listening: bool, stopping: bool) -> Value {
        json!({
            "schema_version": SCHEMA,
            "supported": supported(),
            "folder": chosen.map_or_else(|| own_folder_shown(own), Place::shown),
            "state": self.state_word(chosen, listening, stopping),
            "taken": listening && self.taken,
            // The listener that runs was started with another folder.
            "next_start": listening && chosen != self.chosen.as_ref(),
            "line": self.line,
            "last": self.last,
            "hold": self.hold.as_ref().map(|hold| json!({"pids": hold.pids, "name": hold.name})),
            "job": self.job.as_ref().map(|job| json!({
                "tier": job.tier,
                "batch": job.batch,
                "model": job.model,
                "benchmark": job.benchmark.map(|(number, of, name)| json!({"number": number, "of": of, "name": name})),
                "answered": job.answered.map(|(count, of)| json!({"count": count, "of": of})),
            })),
        })
    }

    /// The words that end the hold that a person was shown, or why it cannot be ended now. Python compares the name
    /// again with what is on the disk, and ends nothing if a record came since.
    fn begin_clearing(&mut self, name: &str) -> Result<Vec<String>, String> {
        if self.clearing {
            return Err("The hold is being ended already.".into());
        }
        if self.hold.as_ref().and_then(|hold| hold.name.as_deref()) != Some(name) {
            return Err(HOLD_CHANGED.into());
        }
        let kept = self.state.as_ref().and_then(|path| path.to_str());
        let kept = kept.ok_or(UNAVAILABLE)?;
        self.clearing = true;
        Ok(
            ["experimental-worker", "--clear-hold", name, "--state", kept]
                .map(String::from)
                .to_vec(),
        )
    }

    /// `said` is what the command printed: where something was added since, that is the hold as it is now.
    fn end_clearing(&mut self, name: &str, cleared: bool, said: &str) -> Result<(), String> {
        self.clearing = false;
        self.hear(said);
        let same = |hold: &Hold| hold.name.as_deref() == Some(name);
        match (cleared, self.hold.as_ref().map(same)) {
            (true, Some(true)) => self.hold = None,
            (true, _) => {}
            (false, Some(true)) => {
                return Err("The hold could not be ended, so it still stands.".into())
            }
            (false, _) => return Err(HOLD_CHANGED.into()),
        }
        Ok(())
    }
}

// What the window can ask ---------------------------------------------------------------------------

fn status_now(listener: &ListenerProcess) -> Result<Value, String> {
    let chosen = read_folder(&settings_file(&runner_config_dir()?));
    let (listening, stopping) = listener.alive()?;
    let index = listener.index.lock().map_err(|_| UNAVAILABLE)?;
    Ok(index.status(&own_folder()?, chosen.as_ref(), listening, stopping))
}

/// Reads what is known. It starts nothing and asks no Hub.
#[tauri::command]
pub(crate) fn desktop_index_jobs_status(
    listener: State<'_, ListenerProcess>,
) -> Result<Value, String> {
    status_now(&listener)
}

/// Name another folder for models, from the next start of listening on. What is in the old one stays there.
#[tauri::command]
pub(crate) fn set_desktop_index_folder(
    listener: State<'_, ListenerProcess>,
    folder: String,
) -> Result<Value, String> {
    write_folder(
        &settings_file(&runner_config_dir()?),
        &Place::choose(&folder)?,
    )?;
    status_now(&listener)
}

/// End the hold, after a person has said that they looked. `name` is Runner's for the records that the window showed them.
/// A listener that waits for it goes on by itself.
#[tauri::command]
pub(crate) async fn clear_desktop_index_hold(
    app: AppHandle,
    listener: State<'_, ListenerProcess>,
    name: String,
) -> Result<Value, String> {
    let _work = crate::background::WorkGuard::begin()?;
    let words = {
        let mut index = listener.index.lock().map_err(|_| UNAVAILABLE)?;
        index.begin_clearing(&name)?
    };
    let mut said = Vec::new();
    let cleared = match experiments::spawn(&app, words, None) {
        Err(_) => false,
        Ok((mut events, _child)) => tokio::time::timeout(CLEAR_WITHIN, async {
            while let Some(event) = events.recv().await {
                match event {
                    CommandEvent::Terminated(ended) => return ended.code == Some(0),
                    CommandEvent::Stderr(bytes) if said.len() + bytes.len() <= SAID_BYTES => {
                        said.extend(bytes);
                        said.push(b'\n');
                    }
                    _ => {}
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
        .end_clearing(&name, cleared, &String::from_utf8_lossy(&said))?;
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
        fn own(&self) -> PathBuf {
            self.home.join("own")
        }
        fn chosen(&self) -> Place {
            Place::choose(&self.models()).unwrap()
        }
        fn started(&self, chosen: Option<Place>, id: Option<&str>) -> (Vec<String>, IndexJobs) {
            IndexJobs::started_with(&self.home, chosen, id)
        }
        /// One that the Hub has answered.
        fn listener(&self) -> IndexJobs {
            let mut index = self.started(None, Some("runner_one")).1;
            index.hear(TAKEN);
            index
        }
        fn shown(&self, index: &IndexJobs, listening: bool) -> Value {
            index.status(&self.own(), None, listening, false)
        }
        fn shown_with(&self, index: &IndexJobs, chosen: &Place, listening: bool) -> Value {
            index.status(&self.own(), Some(chosen), listening, false)
        }
    }

    const HELD: &str = "this machine is on hold: a program that the model wrote from xjob-0123456789abcdef may still be running, so no job from the Hub is started here, also after a restart. Check and end PID 54321, 54322 first. Then end the hold with: infergrade experimental-worker --clear-hold 0123456789abcdef --state /Users/ada";

    #[test]
    fn a_listener_takes_index_jobs_into_runners_own_folder_until_a_person_chooses_another() {
        let bench = Bench::new();
        let file = settings_file(&bench.home);
        assert_eq!(read_folder(&file), None);
        let state = bench.home.join("index-jobs").join("runner_one");
        let kept = ["--state", state.to_str().unwrap()];
        let (own, index) = bench.started(None, Some("runner_one"));
        assert_eq!(own, kept); // Runner's own folder is Runner's to name and to make
        assert!(index.taken && !index.running());
        let shown = bench.shown(&index, true);
        assert_eq!(
            (
                &shown["state"],
                &shown["folder"]["path"],
                &shown["folder"]["missing"]
            ),
            (&json!("asking"), &json!(bench.own().to_str()), &Value::Null)
        );
        #[cfg(unix)]
        assert!(shown["folder"]["free_bytes"].as_u64().is_some());
        assert!(!bench.own().exists()); // looking makes nothing
        for wrong in ["", "models", "/no/such/folder", "/tmp\n"] {
            assert!(Place::choose(wrong).is_err(), "{wrong:?}");
        }
        write_folder(&file, &bench.chosen()).unwrap();
        assert_eq!(read_folder(&file), Some(bench.chosen()));
        let (words_now, _) = bench.started(read_folder(&file), Some("runner_one"));
        let chosen = [kept[0], kept[1], "--files", &bench.models()].map(String::from);
        assert_eq!(words_now, chosen);
        // Without an identity of its own there is no folder for its jobs.
        for unknown in [None, Some("../elsewhere"), Some("")] {
            let (words, index) = bench.started(None, unknown);
            assert_eq!(words, ["--no-capability-index"]);
            assert_eq!(bench.shown(&index, true)["state"], "not_paired");
        }
    }

    #[test]
    fn anything_odd_in_the_file_is_no_chosen_folder() {
        let bench = Bench::new();
        let file = settings_file(&bench.home);
        for text in [
            "",
            "[]",
            r#"{"schema_version": "infergrade.desktop_index_jobs.v1"}"#,
            r#"{"schema_version": "infergrade.desktop_index_jobs.v1", "folder": "models", "drive": "/"}"#,
            r#"{"schema_version": "infergrade.desktop_index_jobs.v1", "folder": "/"}"#,
            r#"{"schema_version": "other", "folder": "/", "drive": "/"}"#,
        ] {
            fs::write(&file, text).unwrap();
            assert_eq!(read_folder(&file), None, "{text}");
        }
    }

    #[test]
    fn a_missing_drive_is_no_empty_folder_and_ordinary_listening_goes_on_without_it() {
        let bench = Bench::new();
        // The folder is there under its name, but on another drive than the chosen one.
        let away = Place {
            drive: bench.home.join("not-mounted"),
            ..bench.chosen()
        };
        let state = bench.home.join("index-jobs").join("runner_one");
        let without = ["--state", state.to_str().unwrap(), "--no-capability-index"];
        let (words, index) = bench.started(Some(away.clone()), Some("runner_one"));
        assert_eq!(words, without);
        let shown = bench.shown_with(&index, &away, true);
        assert_eq!(
            (&shown["state"], &shown["folder"]["free_bytes"]),
            (&json!("drive_missing"), &Value::Null)
        );
        // The drive is back: a listener that was started without it takes them from its next start on.
        let back = bench.shown_with(&index, &bench.chosen(), true);
        assert_eq!(back["state"], "next_start");
        // The drive is there, and somebody moved the folder away. Nothing makes a new one.
        let chosen = bench.chosen();
        fs::remove_dir(bench.models()).unwrap();
        let (words, index) = bench.started(Some(chosen.clone()), Some("runner_one"));
        assert_eq!(words, without);
        let shown = bench.shown_with(&index, &chosen, false);
        assert_eq!(shown["state"], "folder_missing");
        assert!(!Path::new(&bench.models()).exists());
    }

    #[test]
    fn the_window_hears_what_runs_and_how_far_in_words_of_our_own() {
        let bench = Bench::new();
        let mut index = bench.listener();
        let shown = |index: &IndexJobs| bench.shown(index, true);
        // An ordinary benchmark says nothing about index jobs.
        index.hear("Claimed run run_1.\nloading the model\n12 of 30 items answered");
        assert_eq!(
            (&shown(&index)["state"], &shown(&index)["line"]),
            (&json!("waiting"), &Value::Null)
        );
        for (line, field, value) in [
            ("job xjob-0123456789abcdef: capability-index, tier Standard, batch 2, model spark-x2.6-4b", "/state", json!("running")),
            ("fetching spark-x2.6-4b-q4.gguf, 21.7 GB", "/line", json!("Downloading spark-x2.6-4b-q4.gguf, 21.7 GB.")),
            ("fetching llama-b13714-cuda.tar.gz, 0.8 GB", "/line", json!("Downloading llama.cpp, 0.8 GB.")),
            ("fetching llama-b13714-metal.tar.gz, 0.0 GB", "/line", json!("Downloading llama.cpp.")),
            ("fetching /Users/ada/m.gguf, 2.0 GB", "/line", json!("Downloading a file, 2.0 GB.")),
            ("using the model file already in /Users/ada", "/job", json!({"tier": "Standard", "batch": 2, "model": "spark-x2.6-4b", "benchmark": null, "answered": null})),
            ("  spark-x2.6-4b-q4.gguf: 1.2 of 21.7 GB", "/line", json!("Downloading spark-x2.6-4b-q4.gguf: 1.2 of 21.7 GB.")),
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
        assert_eq!(
            index.status(&bench.own(), None, true, true)["state"],
            "stopping"
        );
        index.ended();
        assert_eq!(bench.shown(&index, false)["state"], "not_listening");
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
            let shown = bench.shown(&index, true);
            assert_eq!(shown["state"], state, "{reason}");
            assert!(!shown.to_string().contains("ada"));
            index.hear(TAKEN_AGAIN);
            assert_eq!(bench.shown(&index, true)["state"], "waiting");
        }
    }

    #[test]
    fn it_waits_for_a_run_only_once_the_hub_has_answered() {
        let bench = Bench::new();
        let (_, mut index) = bench.started(None, Some("runner_one"));
        let state = |index: &IndexJobs| bench.shown(index, true)["state"].clone();
        assert_eq!(state(&index), "asking");
        index.hear("offers capability-index jobs that name their model");
        assert_eq!(state(&index), "asking");
        index.hear(&format!("{NONE_TAKEN}the Hub does not give them to this account or machine (HTTP 403). Ordinary jobs go on"));
        assert_eq!(state(&index), "not_given");
        index.hear(TAKEN_AGAIN);
        assert_eq!(state(&index), "waiting");
        index.ended(); // the next listener has not been answered yet
        assert_eq!(state(&index), "asking");
        index.hear(TAKEN);
        assert_eq!(state(&index), "waiting");
    }

    #[test]
    fn a_folder_that_went_away_during_a_run_is_said_at_once_with_what_became_of_the_run() {
        let bench = Bench::new();
        let mut index = bench.listener();
        index.hear("job xjob-0123456789abcdef: capability-index, tier Standard, model m");
        index.hear("fetching m.gguf, 2.0 GB");
        index.hear("gave job xjob-0123456789abcdef back to the queue: the folder for models is gone, or another one is in its place, so nothing more was written. Connect its drive or put the folder back, and start again");
        index.hear("no capability index jobs are taken: the folder for models is not there, or its drive is not connected: /Volumes/ada");
        let shown = bench.shown(&index, true);
        assert_eq!(
            (&shown["state"], &shown["job"]),
            (&json!("folder_away"), &Value::Null)
        );
        assert!(shown["last"]
            .as_str()
            .unwrap()
            .contains("went away during the last run"));
        assert!(!shown.to_string().contains("ada"));
    }

    #[test]
    fn another_folder_counts_from_the_next_start_and_leaves_the_job_alone() {
        let bench = Bench::new();
        let mut index = bench.listener();
        assert_eq!(bench.shown(&index, true)["next_start"], false);
        index.hear("job xjob-0123456789abcdef: capability-index, tier Standard, model m");
        assert!(index.running());
        let shown = bench.shown_with(&index, &bench.chosen(), true);
        assert_eq!(
            (&shown["state"], &shown["next_start"]),
            (&json!("running"), &json!(true))
        );
        let shown = bench.shown_with(&index, &bench.chosen(), false);
        assert_eq!(shown["next_start"], false);
    }

    #[test]
    fn a_hold_is_shown_and_ended_also_where_the_drive_is_away_and_no_index_jobs_are_taken() {
        let bench = Bench::new();
        let away = Place {
            drive: bench.home.join("not-mounted"),
            ..bench.chosen()
        };
        let (_, mut index) = bench.started(Some(away.clone()), Some("runner_one"));
        assert_eq!(
            bench.shown_with(&index, &away, true)["state"],
            "drive_missing"
        );
        index.hear(HELD);
        let shown = bench.shown_with(&index, &away, true);
        assert_eq!(
            (&shown["state"], &shown["taken"]),
            (&json!("hold"), &json!(false))
        );
        assert!(index.begin_clearing("0123456789abcdef").is_ok());
        index.end_clearing("0123456789abcdef", true, "").unwrap();
        assert_eq!(
            bench.shown_with(&index, &away, true)["state"],
            "drive_missing"
        );
        index.hear(HELD);
        index.hear(HOLD_ENDED); // by a person at the command line
        assert_eq!(
            bench.shown_with(&index, &away, true)["state"],
            "drive_missing"
        );
    }

    #[test]
    fn a_hold_ends_only_by_the_name_that_a_person_was_shown() {
        let bench = Bench::new();
        let mut index = bench.listener();
        index.hear("job xjob-0123456789abcdef: capability-index, tier Standard, model m");
        index.hear("failed job xjob-0123456789abcdef: words\n");
        index.hear(HELD);
        let shown = bench.shown(&index, true);
        assert_eq!(
            (&shown["state"], &shown["hold"]),
            (
                &json!("hold"),
                &json!({"pids": [54321, 54322], "name": "0123456789abcdef"})
            )
        );
        assert!(!shown.to_string().contains("ada"));
        index.ended();
        assert_eq!(bench.shown(&index, false)["state"], "hold");
        assert!(index.begin_clearing("fedcba9876543210").is_err());
        let state = bench.home.join("index-jobs/runner_one");
        assert_eq!(
            index.begin_clearing("0123456789abcdef").unwrap(),
            [
                "experimental-worker",
                "--clear-hold",
                "0123456789abcdef",
                "--state",
                state.to_str().unwrap()
            ]
        );
        assert_eq!(bench.shown(&index, true)["state"], "clearing");
        assert!(index.begin_clearing("0123456789abcdef").is_err()); // one at a time
        assert!(index.end_clearing("0123456789abcdef", false, "").is_err());
        assert_eq!(bench.shown(&index, true)["state"], "hold");
        // A second attempt left the same processes meanwhile: nothing ended, and the new hold is shown.
        index.begin_clearing("0123456789abcdef").unwrap();
        let now = HELD.replace("0123456789abcdef --state", "fedcba9876543210 --state");
        let refused = index
            .end_clearing("0123456789abcdef", false, &now)
            .unwrap_err();
        assert!(refused.contains("has changed"));
        assert_eq!(
            bench.shown(&index, true)["hold"]["name"],
            "fedcba9876543210"
        );
        // One that is heard of while the other is ended stays too.
        index.begin_clearing("fedcba9876543210").unwrap();
        index.hear(HELD);
        index.end_clearing("fedcba9876543210", true, "").unwrap();
        assert_eq!(
            bench.shown(&index, true)["hold"]["name"],
            "0123456789abcdef"
        );
        index.begin_clearing("0123456789abcdef").unwrap();
        index.end_clearing("0123456789abcdef", true, "").unwrap();
        assert_eq!(bench.shown(&index, true)["state"], "asking"); // a new listener, which the Hub has not answered yet
                                                                  // No disk has taken it yet, so there is nothing to end.
        index.hear("this machine is on hold: words. Check and end PID 7 first. The hold could not be written down: words");
        let shown = bench.shown(&index, true);
        assert_eq!(shown["hold"], json!({"pids": [7], "name": null}));
        assert!(index.begin_clearing("").is_err());
    }
}
