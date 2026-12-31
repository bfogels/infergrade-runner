//! Native admission and exit guards: a hidden window must never be an orphaned job.
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};
use tauri::async_runtime::Receiver;
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_shell::process::{Command, CommandChild, CommandEvent};

/// How long an end that cannot be refused waits for what still works: a logout must not hang. A choice, not a measurement.
const LAST_WAIT: Duration = Duration::from_secs(20);
const LAST_LOOK: Duration = Duration::from_millis(50);
/// When that wait is over. It is one wait, also where the end is asked for twice.
static LAST_CALL: OnceLock<Instant> = OnceLock::new();
/// How long the window's thread has to end the app in its own way after that.
#[cfg(unix)]
const LAST_WORD: Duration = Duration::from_secs(3);

#[derive(Debug, PartialEq)]
enum CloseAction {
    Hide,
    Block,
    Close,
}

/// After a request to stop that failed, the next one waits this long.
const ASK_AGAIN: Duration = Duration::from_secs(1);
const QUITTING: &str = "Runner is quitting. Reopen it before starting work.";

/// Tells a child to read its stdin as a request to stop (stop_latch.py). A signal that comes while Python still starts is lost. This pipe
/// keeps the word, and the system closes it when this app is gone, which the listener takes for the same.
const STOP_ON_STDIN: &str = "INFERGRADE_STOP_ON_STDIN";
const STOP_WORD: &[u8] = b"stop\n";
/// What a listener says when it has read that. From then on it takes no job.
const STOP_HEARD: &str = "asked to stop: no new job is taken";
type Latch = Box<dyn FnMut() + Send>;

/// What became of the request to stop. A child gets one that is accepted, whoever comes first: a person or the end of the app.
#[derive(Clone, Copy, PartialEq)]
enum Request {
    None,
    Failed(Instant),
    /// The word is in its pipe and the signal was sent. Whether it was ready to hear that one, nobody knows.
    Accepted,
    /// It said that it stops.
    Heard,
}

/// A child of this app, from its start until its end was seen.
struct Worker {
    id: u64,
    pid: u32,
    request: Request,
    latch: Latch,
}

#[derive(Debug, PartialEq)]
enum Asked {
    Now,
    /// The word waits for it, so nothing is sent again.
    Before,
    Stopping,
    Ended,
}

/// What this file asks of the system. The tests have one of their own.
trait System {
    /// Whether this number still stands for a child of ours. Once a child was waited for, its number can become another program's.
    fn ours(&self, pid: u32) -> bool;
    fn ask(&self, pid: u32) -> Result<(), String>;
    /// Whether this process itself runs a model for a check.
    fn busy(&self) -> bool;
}

struct Os;
impl System for Os {
    #[cfg(unix)]
    fn ours(&self, pid: u32) -> bool {
        // Looks and takes nothing: the shell plugin still learns of the end.
        let look = libc::WEXITED | libc::WNOHANG | libc::WNOWAIT;
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        unsafe { libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, look) == 0 }
    }
    /// Windows gives a number to nobody else while the shell plugin holds the process.
    #[cfg(windows)]
    fn ours(&self, _pid: u32) -> bool {
        true
    }
    /// SIGINT lets Python stop its model servers and give its job back. On Windows this ends the whole tree by force.
    fn ask(&self, pid: u32) -> Result<(), String> {
        #[cfg(unix)]
        let sent = unsafe { libc::kill(pid as libc::pid_t, libc::SIGINT) } == 0;
        #[cfg(windows)]
        let sent = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status()
            .is_ok_and(|status| status.success());
        if sent {
            Ok(())
        } else {
            Err("Could not request interruption. Keep Runner open.".into())
        }
    }
    fn busy(&self) -> bool {
        infergrade_runner_engine::native_run_active()
    }
}

#[derive(Default)]
struct Lifecycle {
    active: usize,
    /// Starts that were let through and have not said yet what came of them.
    starting: usize,
    workers: Vec<Worker>,
    last_id: u64,
    /// The system ends this app, and nobody can refuse that.
    ordered: bool,
    maintenance: bool,
    exclusive: bool,
    exiting: bool,
    keep_running: bool,
    tray_available: bool,
    warning: Option<String>,
}
impl Lifecycle {
    fn admit(&mut self) -> Result<(), String> {
        if self.exclusive {
            return Err("A private benchmark is active. Wait for it to finish or stop it.".into());
        }
        if self.maintenance {
            return Err("Cache cleanup is active. Try again after it finishes.".into());
        }
        if self.exiting {
            return Err(QUITTING.into());
        }
        self.active += 1;
        Ok(())
    }
    fn admit_exclusive(&mut self) -> Result<(), String> {
        if self.active > 0 || self.exiting || self.maintenance || self.exclusive {
            return Err(
                "Finish active work and stop listening before starting a private benchmark.".into(),
            );
        }
        self.active = 1;
        self.exclusive = true;
        Ok(())
    }
    fn request_exit(&mut self) -> bool {
        if self.active > 0 && !self.ordered {
            return false;
        }
        self.exiting = true;
        true
    }
    fn close_action(&mut self) -> CloseAction {
        if self.can_hide() {
            return CloseAction::Hide;
        }
        if self.request_exit() {
            CloseAction::Close
        } else {
            CloseAction::Block
        }
    }
    fn can_hide(&self) -> bool {
        self.keep_running && self.tray_available
    }
    /// The one place that asks a child to stop. Whoever calls holds the lock, so a child cannot be asked twice, nor end unseen in between.
    fn ask(&mut self, id: u64, system: &impl System) -> Result<Asked, String> {
        let Some(at) = self.workers.iter().position(|worker| worker.id == id) else {
            return Ok(Asked::Ended);
        };
        match self.workers[at].request {
            Request::Accepted => return Ok(Asked::Before),
            Request::Heard => return Ok(Asked::Stopping),
            Request::None | Request::Failed(_) => {}
        }
        let pid = self.workers[at].pid;
        if !system.ours(pid) {
            self.workers.remove(at);
            return Ok(Asked::Ended);
        }
        (self.workers[at].latch)(); // before the signal, which can be lost
        let sent = system.ask(pid);
        self.workers[at].request = match sent {
            Ok(()) => Request::Accepted,
            Err(_) => Request::Failed(Instant::now()),
        };
        sent.map(|()| Asked::Now)
    }
    /// Asks whoever was not asked yet, and says whether anything still runs or starts.
    fn finish(&mut self, system: &impl System) -> bool {
        self.exiting = true;
        self.workers.retain(|worker| system.ours(worker.pid));
        let left: Vec<u64> = self
            .workers
            .iter()
            .filter(|worker| match worker.request {
                Request::None => true,
                Request::Failed(at) => at.elapsed() >= ASK_AGAIN,
                Request::Accepted | Request::Heard => false,
            })
            .map(|worker| worker.id)
            .collect();
        for id in left {
            let _ = self.ask(id, system);
        }
        self.starting > 0 || !self.workers.is_empty() || system.busy()
    }
}
fn lifecycle() -> &'static Mutex<Lifecycle> {
    static STATE: OnceLock<Mutex<Lifecycle>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Lifecycle::default()))
}
/// The state, also after a panic somewhere: a child that is not known cannot be stopped.
fn hold(lifecycle: &Mutex<Lifecycle>) -> MutexGuard<'_, Lifecycle> {
    lifecycle.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Stands for a child in the state. Its end is said by `Events`, and nothing else takes it out.
#[derive(Clone, Copy)]
struct Registered {
    lifecycle: &'static Mutex<Lifecycle>,
    id: u64,
}
impl Registered {
    fn ask(&self, system: &impl System) -> Result<Asked, String> {
        hold(self.lifecycle).ask(self.id, system)
    }
    fn set(&self, request: Request) {
        let mut state = hold(self.lifecycle);
        if let Some(worker) = state.workers.iter_mut().find(|worker| worker.id == self.id) {
            worker.request = request;
        }
    }
    fn ended(self) {
        hold(self.lifecycle)
            .workers
            .retain(|worker| worker.id != self.id);
    }
}

/// Starts a child, or refuses once the app ends. A start that was under way by then is waited for, and its child is asked to stop at once.
fn start_in<C>(
    lifecycle: &'static Mutex<Lifecycle>,
    system: &impl System,
    spawn: impl FnOnce() -> Result<(C, u32, Latch), String>,
) -> Result<(C, u32, Registered), String> {
    {
        let mut state = hold(lifecycle);
        if state.exiting {
            return Err(QUITTING.into());
        }
        state.starting += 1;
    }
    let started = spawn();
    let mut state = hold(lifecycle);
    state.starting -= 1;
    let (child, pid, latch) = started?;
    state.last_id += 1;
    let id = state.last_id;
    state.workers.push(Worker {
        id,
        pid,
        request: Request::None,
        latch,
    });
    if state.exiting {
        // Whoever waits may have given up already.
        let _ = state.ask(id, system);
    }
    drop(state);
    Ok((child, pid, Registered { lifecycle, id }))
}

/// The shell plugin's side of a child, which has the only writing end of its stdin.
type Handle = Arc<Mutex<Option<CommandChild>>>;

/// A child that this app started and still has to look after. While it is not dropped, a listener knows that this app is there.
pub(crate) struct Child {
    pid: u32,
    handle: Handle,
    registered: Registered,
}
impl Child {
    pub(crate) fn pid(&self) -> u32 {
        self.pid
    }
    /// Asks it to stop. Nothing is sent where it was asked before or has ended.
    pub(crate) fn stop(&self) -> Result<(), String> {
        self.registered.ask(&Os).map(|_| ())
    }
    /// Ends it by force, after which nobody asks it any more.
    pub(crate) fn kill(self) -> Result<(), String> {
        self.registered.set(Request::Accepted);
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        handle.map_or(Ok(()), CommandChild::kill).map_err(|error| {
            self.registered.set(Request::Failed(Instant::now()));
            error.to_string()
        })
    }
}

/// What a child says. With the word of its end it is taken out of the state, before anybody else hears it and whatever is still done with its result.
pub(crate) struct Events {
    from: Receiver<CommandEvent>,
    registered: Option<Registered>,
}
impl Events {
    pub(crate) async fn recv(&mut self) -> Option<CommandEvent> {
        let event = self.from.recv().await;
        match &event {
            Some(CommandEvent::Terminated(_)) => {
                if let Some(registered) = self.registered.take() {
                    registered.ended();
                }
            }
            Some(CommandEvent::Stderr(line)) if line.trim_ascii() == STOP_HEARD.as_bytes() => {
                if let Some(registered) = &self.registered {
                    registered.set(Request::Heard);
                }
            }
            _ => {}
        }
        event
    }
}
#[cfg(test)]
impl From<Receiver<CommandEvent>> for Events {
    fn from(from: Receiver<CommandEvent>) -> Self {
        Self {
            from,
            registered: None,
        }
    }
}

/// The only way in which this app starts Runner's own program.
pub(crate) fn start(command: Command) -> Result<(Events, Child), String> {
    let ((from, handle), pid, registered) = start_in(lifecycle(), &Os, || {
        let (events, child) = command
            .env(STOP_ON_STDIN, "1")
            .spawn()
            .map_err(|error| error.to_string())?;
        let pid = child.pid();
        let handle: Handle = Arc::new(Mutex::new(Some(child)));
        let pipe = Arc::downgrade(&handle);
        let latch = move || {
            // Not where the child is given up already: then its pipe is closed, and that says the same.
            let Some(handle) = pipe.upgrade() else { return };
            let mut handle = handle.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(child) = handle.as_mut() {
                let _ = child.write(STOP_WORD); // a child that has closed it does not listen for jobs
            }
        };
        Ok(((events, handle), pid, Box::new(latch) as Latch))
    })?;
    let events = Events {
        from,
        registered: Some(registered),
    };
    Ok((
        events,
        Child {
            pid,
            handle,
            registered,
        },
    ))
}

pub(crate) struct Output {
    pub(crate) code: Option<i32>,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
}
/// Runs a short command to its end.
pub(crate) async fn output(command: Command) -> Result<Output, String> {
    let (mut events, _child) = start(command)?;
    let mut output = Output {
        code: None,
        stdout: Vec::new(),
        stderr: Vec::new(),
    };
    while let Some(event) = events.recv().await {
        match event {
            CommandEvent::Terminated(ended) => output.code = ended.code,
            CommandEvent::Stdout(line) => {
                output.stdout.extend(line);
                output.stdout.push(b'\n');
            }
            CommandEvent::Stderr(line) => {
                output.stderr.extend(line);
                output.stderr.push(b'\n');
            }
            _ => {}
        }
    }
    Ok(output)
}

pub(crate) struct WorkGuard {
    _lease: crate::cache_lease::ReadLease,
    exclusive: bool,
}
impl WorkGuard {
    pub(crate) fn begin() -> Result<Self, String> {
        let lease = crate::cache_lease::ReadLease::acquire(&crate::desktop_artifact_cache_dir()?)?;
        lifecycle()
            .lock()
            .map_err(|_| "Runner lifecycle is unavailable".to_string())?
            .admit()?;
        Ok(Self {
            _lease: lease,
            exclusive: false,
        })
    }
    pub(crate) fn begin_exclusive() -> Result<Self, String> {
        let lease = crate::cache_lease::ReadLease::acquire(&crate::desktop_artifact_cache_dir()?)?;
        let mut state = lifecycle()
            .lock()
            .map_err(|_| "Runner lifecycle is unavailable")?;
        state.admit_exclusive()?;
        Ok(Self {
            _lease: lease,
            exclusive: true,
        })
    }
}
impl Drop for WorkGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = lifecycle().lock() {
            state.active = state.active.saturating_sub(1);
            if self.exclusive {
                state.exclusive = false;
            }
        }
    }
}
/// On the way out, where nobody can refuse any more. From here on nothing starts, and each child is asked once to stop, so that a run
/// can go back to the queue and its model server ends. False if something was not done in time: it has been asked and ends by itself.
fn stop_workers(lifecycle: &Mutex<Lifecycle>, system: &impl System, within: Duration) -> bool {
    let until = Instant::now() + within;
    loop {
        // Again each time: a start that was under way can bring one more.
        if !hold(lifecycle).finish(system) {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(LAST_LOOK);
    }
}
fn stop_all_work() {
    let until = *LAST_CALL.get_or_init(|| Instant::now() + LAST_WAIT);
    infergrade_runner_engine::end_native_runs();
    let left = until.saturating_duration_since(Instant::now());
    stop_workers(lifecycle(), &Os, left);
}
/// `kill`, and the end of a session on Linux. Without this the app would be gone at once, and the listener would go on without it.
#[cfg(unix)]
fn end_when_told(app: AppHandle) {
    use tokio::signal::unix::{signal, SignalKind};
    tauri::async_runtime::spawn(async move {
        let Ok(mut told) = signal(SignalKind::terminate()) else {
            return;
        };
        told.recv().await;
        if let Ok(mut state) = lifecycle().lock() {
            state.ordered = true;
        }
        // The window's thread can be held up, as by a question of the Keychain, so this does not wait for it: neither with the
        // work nor with the end.
        let _ = tauri::async_runtime::spawn_blocking(stop_all_work).await;
        app.exit(128 + libc::SIGTERM);
        tokio::time::sleep(LAST_WORD).await;
        std::process::exit(128 + libc::SIGTERM);
    });
}
pub(crate) struct MaintenanceGuard;
impl MaintenanceGuard {
    pub(crate) fn begin() -> Result<Self, String> {
        let mut state = lifecycle()
            .lock()
            .map_err(|_| "Runner lifecycle is unavailable")?;
        if state.active > 0 || state.exiting {
            return Err(
                "Finish active work and stop listening before clearing cache space.".into(),
            );
        }
        state.maintenance = true;
        state.active = 1;
        Ok(Self)
    }
}
impl Drop for MaintenanceGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = lifecycle().lock() {
            state.maintenance = false;
            state.active = state.active.saturating_sub(1);
        }
    }
}
fn preference_path() -> Result<std::path::PathBuf, String> {
    Ok(crate::runner_config_dir()?.join("desktop-background.json"))
}
fn read_preference(path: &Path) -> Result<bool, String> {
    match fs::metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Ok(meta) if meta.is_file() && meta.len() <= 4096 => {}
        _ => return Err("Could not read background preference. Close-to-tray is disabled.".into()),
    }
    let value: Value = serde_json::from_slice(
        &fs::read(path).map_err(|_| "Could not read background preference.")?,
    )
    .map_err(|_| "Could not read background preference. Close-to-tray is disabled.")?;
    value
        .get("keep_running")
        .and_then(Value::as_bool)
        .ok_or_else(|| "Invalid background preference. Close-to-tray is disabled.".into())
}
fn write_preference(path: &Path, enabled: bool) -> Result<(), String> {
    fs::create_dir_all(
        path.parent()
            .ok_or("Background preference directory is unavailable.")?,
    )
    .map_err(|_| "Could not create background preference directory.")?;
    let temporary = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let result = (|| -> std::io::Result<()> {
        let mut file = options.open(&temporary)?;
        file.write_all(serde_json::to_string(&json!({"schema_version":"infergrade.desktop_background.v1","keep_running":enabled}))?.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.map_err(|_| "Could not save background preference. The setting was not changed.".into())
}
#[tauri::command]
pub(crate) fn desktop_background_status() -> Result<Value, String> {
    let state = lifecycle()
        .lock()
        .map_err(|_| "Runner lifecycle is unavailable".to_string())?;
    Ok(
        json!({"keep_running":state.keep_running,"tray_available":state.tray_available,"warning":state.warning}),
    )
}
#[tauri::command]
pub(crate) fn set_desktop_keep_running(enabled: bool) -> Result<Value, String> {
    let mut state = lifecycle()
        .lock()
        .map_err(|_| "Runner lifecycle is unavailable".to_string())?;
    if enabled && !state.tray_available {
        return Err(
            "The system tray is unavailable. Keep this window open while Runner works.".into(),
        );
    }
    if state.exiting {
        return Err("Runner is quitting.".into());
    }
    write_preference(&preference_path()?, enabled)?;
    state.keep_running = enabled;
    state.warning = None;
    drop(state);
    desktop_background_status()
}
pub(crate) fn show_window(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}
fn blocked_exit(app: &AppHandle) {
    show_window(app);
    let _=app.emit("infergrade-background-exit-blocked",json!({"message":"Runner is working. Stop listening or wait for the local check to finish before quitting."}));
}
const SHOW: &str = "show-runner";
const QUIT: &str = "quit-runner";
/// Whether a predefined menu item with this text is the standard Quit. Tauri tells neither its kind nor its action, only its text, which can
/// have the app's name behind it and `&` as the mark of a key.
#[cfg(any(target_os = "macos", test))]
fn is_standard_quit(text: &str) -> bool {
    text.replace('&', "").split_whitespace().next() == Some("Quit")
}
/// The standard menu of macOS with a Quit of our own. The standard one ends the app in a way that nobody can refuse (`terminate:`).
#[cfg(target_os = "macos")]
pub(crate) fn menu(app: &AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    use tauri::menu::{Menu, MenuItem, MenuItemKind};
    let menu = Menu::default(app)?;
    if let Some(MenuItemKind::Submenu(first)) = menu.items()?.into_iter().next() {
        let mut place = None;
        // From the end, so that a removal moves none that is still to come.
        for (at, item) in first.items()?.iter().enumerate().rev() {
            if let MenuItemKind::Predefined(item) = item {
                if is_standard_quit(&item.text()?) {
                    first.remove_at(at)?;
                    place = Some(at);
                }
            }
        }
        let title = format!("Quit {}", app.package_info().name);
        let quit = MenuItem::with_id(app, QUIT, title, true, Some("Cmd+Q"))?;
        if let Some(at) = place {
            first.insert(&quit, at)?;
        } else {
            eprintln!(
                "The standard Quit was not found in the menu, so Runner's own was put at its end."
            );
            first.append(&quit)?;
        }
    }
    Ok(menu)
}
/// From the menu and from the tray.
pub(crate) fn menu_event(app: &AppHandle, event: tauri::menu::MenuEvent) {
    match event.id.as_ref() {
        SHOW => show_window(app),
        QUIT => app.exit(0),
        _ => {}
    }
}
pub(crate) fn initialize(app: &AppHandle) {
    #[cfg(unix)]
    end_when_told(app.clone());
    use tauri::{
        menu::{Menu, MenuItem},
        tray::TrayIconBuilder,
    };
    let tray_result = (|| -> tauri::Result<()> {
        let show = MenuItem::with_id(app, SHOW, "Show Runner", true, None::<&str>)?;
        let quit = MenuItem::with_id(app, QUIT, "Quit Runner", true, None::<&str>)?;
        let menu = Menu::with_items(app, &[&show, &quit])?;
        let mut tray = TrayIconBuilder::with_id("infergrade-runner")
            .tooltip("InferGrade Runner")
            .menu(&menu)
            .show_menu_on_left_click(true);
        if let Some(icon) = app.default_window_icon() {
            tray = tray.icon(icon.clone());
        }
        tray.build(app)?;
        Ok(())
    })();
    if let Ok(mut state) = lifecycle().lock() {
        state.tray_available = tray_result.is_ok();
        match preference_path().and_then(|p| read_preference(&p)) {
            Ok(enabled) => state.keep_running = enabled,
            Err(message) => state.warning = Some(message),
        }
        if !state.tray_available {
            state.keep_running = false;
            state.warning = Some(
                "The system tray is unavailable. Keep this window open while Runner works.".into(),
            );
        }
    }
}
pub(crate) fn window_event(window: &tauri::Window, event: &tauri::WindowEvent) {
    if let tauri::WindowEvent::CloseRequested { api, .. } = event {
        let action = lifecycle()
            .lock()
            .map(|mut state| state.close_action())
            .unwrap_or(CloseAction::Block);
        match action {
            CloseAction::Hide => {
                api.prevent_close();
                if window.hide().is_err() {
                    show_window(window.app_handle());
                }
            }
            CloseAction::Block => {
                api.prevent_close();
                blocked_exit(window.app_handle());
            }
            CloseAction::Close => {}
        }
    }
}
pub(crate) fn run_event(app: &AppHandle, event: tauri::RunEvent) {
    match event {
        tauri::RunEvent::ExitRequested { api, .. } => {
            let allowed = lifecycle()
                .lock()
                .map(|mut s| s.request_exit())
                .unwrap_or(false);
            if !allowed {
                api.prevent_exit();
                blocked_exit(app);
            }
        }
        // Nothing works any more after an exit that was asked for. The Dock's Quit and a logout ask nobody.
        tauri::RunEvent::Exit => {
            stop_all_work();
        }
        _ => {}
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn private_admission_requires_idle_and_blocks_other_work_and_exit() {
        let mut state = super::Lifecycle::default();
        state.admit().expect("ordinary work");
        assert!(state.admit_exclusive().is_err());
        state.active = 0;
        state.admit_exclusive().expect("private work when idle");
        assert!(state.admit().is_err());
        assert!(!state.request_exit());
        assert_eq!(state.close_action(), super::CloseAction::Block);
    }

    use super::*;
    #[test]
    fn active_work_refuses_exit_without_losing_admission() {
        let mut state = Lifecycle::default();
        state.admit().unwrap();
        assert!(!state.request_exit());
        assert!(!state.exiting);
        state.active -= 1;
        assert!(state.request_exit());
        assert!(state.admit().is_err());
    }
    #[test]
    fn the_standard_quit_is_known_by_its_text_and_not_by_its_place() {
        for text in [
            "Quit",
            "&Quit",
            "Quit InferGrade Runner",
            "&Quit InferGrade Runner",
            "Quit and Keep Windows", // it ends the app in the same way
        ] {
            assert!(is_standard_quit(text), "{text}");
        }
        for text in [
            "",
            "Hide Others",
            "About Quit",
            "Quitting Time",
            "Close Window",
        ] {
            assert!(!is_standard_quit(text), "{text}");
        }
        let place = |items: &[&str]| items.iter().position(|text| is_standard_quit(text));
        assert_eq!(place(&["About X", "Quit X", "Check for Updates"]), Some(1));
        assert_eq!(place(&["About X", "Hide X"]), None);
    }
    #[test]
    fn an_end_that_the_system_orders_is_not_refused() {
        let mut state = Lifecycle::default();
        state.admit().unwrap();
        assert!(!state.request_exit());
        state.ordered = true;
        assert!(state.request_exit());
        assert!(state.admit().is_err());
    }
    /// Children that are only numbers. One that runs is ours, and each request is written down.
    #[derive(Default)]
    struct Pretend {
        running: Mutex<Vec<u32>>,
        sent: Mutex<Vec<u32>>,
        refuses: Mutex<usize>,
        busy: std::sync::atomic::AtomicBool,
        /// While this one is asked, that one ends and is waited for.
        ends: Option<(u32, u32)>,
    }
    impl Pretend {
        fn with(running: &[u32]) -> Self {
            Self {
                running: Mutex::new(running.to_vec()),
                ..Default::default()
            }
        }
        fn end(&self, pid: u32) {
            self.running.lock().unwrap().retain(|one| *one != pid);
        }
        fn sent(&self) -> Vec<u32> {
            self.sent.lock().unwrap().clone()
        }
    }
    impl System for Pretend {
        fn ours(&self, pid: u32) -> bool {
            self.running.lock().unwrap().contains(&pid)
        }
        fn ask(&self, pid: u32) -> Result<(), String> {
            self.sent.lock().unwrap().push(pid);
            if let Some((_, other)) = self.ends.filter(|(asked, _)| *asked == pid) {
                self.end(other);
            }
            let mut refuses = self.refuses.lock().unwrap();
            if *refuses > 0 {
                *refuses -= 1;
                return Err("not sent".into());
            }
            Ok(())
        }
        fn busy(&self) -> bool {
            self.busy.load(std::sync::atomic::Ordering::SeqCst)
        }
    }
    /// A pipe that nobody reads.
    fn deaf() -> Latch {
        Box::new(|| {})
    }
    const SHORT: Duration = Duration::from_millis(120);
    const LONG: Duration = Duration::from_secs(20);

    fn life() -> &'static Mutex<Lifecycle> {
        Box::leak(Box::default())
    }
    fn begin(
        life: &'static Mutex<Lifecycle>,
        system: &Pretend,
        pid: u32,
    ) -> Result<Registered, String> {
        start_in(life, system, || Ok(((), pid, deaf()))).map(|(_, _, registered)| registered)
    }
    /// Waits until the end of the app has begun.
    fn until_exiting(life: &Mutex<Lifecycle>) {
        while !hold(life).exiting {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_child_that_registers_while_the_end_looks_is_asked_once_and_waited_for() {
        let (life, system) = (life(), Pretend::with(&[103]));
        let (spawned, go) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let system = &system;
            let start = scope.spawn(move || {
                start_in(life, system, || {
                    // It was let through before the end, and is a child only after the end has looked.
                    go.recv_timeout(LONG / 4).unwrap();
                    Ok(((), 103, deaf()))
                })
            });
            while hold(life).starting == 0 {
                std::thread::yield_now();
            }
            let end = scope.spawn(move || stop_workers(life, system, LONG));
            until_exiting(life);
            std::thread::sleep(SHORT);
            assert!(!end.is_finished()); // nobody is registered, and still it does not say that all is done
            spawned.send(()).unwrap();
            let (_, _, registered) = start.join().unwrap().unwrap();
            assert_eq!(system.sent(), [103]);
            system.end(103);
            registered.ended();
            assert!(end.join().unwrap());
        });
        assert_eq!(system.sent(), [103]);
    }
    #[test]
    fn a_start_that_outlasts_the_last_wait_has_its_child_asked_all_the_same() {
        let (life, system) = (life(), Pretend::with(&[102]));
        let (_, _, late) = start_in(life, &system, || {
            assert!(!stop_workers(life, &system, Duration::ZERO));
            Ok(((), 102, deaf()))
        })
        .unwrap();
        assert_eq!(system.sent(), [102]);
        assert_eq!(late.ask(&system), Ok(Asked::Before));
        assert_eq!(system.sent(), [102]);
    }
    #[test]
    fn nothing_starts_once_all_was_done() {
        let (life, system) = (life(), Pretend::with(&[102]));
        assert!(stop_workers(life, &system, Duration::ZERO));
        let started = start_in(life, &system, || -> Result<((), u32, Latch), String> {
            panic!("this must not be spawned")
        });
        assert!(started.is_err_and(|words| words == QUITTING));
        assert!(hold(life).admit().is_err());
        assert_eq!(hold(life).starting, 0);
    }
    #[test]
    fn work_that_was_admitted_and_then_waited_for_something_else_does_not_start_after_the_end() {
        let (life, system) = (life(), Pretend::with(&[104]));
        hold(life).admit().unwrap(); // as the observed check, which then reads the pairing
        let (read, pairing) = tokio::sync::oneshot::channel::<()>();
        let started = tauri::async_runtime::block_on(async {
            let check = async {
                pairing.await.unwrap();
                begin(life, &system, 104).map(|_| ())
            };
            let end = async {
                assert!(stop_workers(life, &system, Duration::ZERO));
                read.send(()).unwrap();
            };
            tokio::join!(check, end).0
        });
        assert!(started.is_err_and(|words| words == QUITTING));
        assert!(system.sent().is_empty());
    }
    #[test]
    fn a_second_child_that_registers_while_the_first_is_asked_is_asked_too() {
        let (life, system) = (life(), Pretend::with(&[104, 105]));
        let first = begin(life, &system, 104).unwrap();
        let (_, _, second) = start_in(life, &system, || {
            // The end begins and asks the first, while the second is on its way.
            assert!(!stop_workers(life, &system, Duration::ZERO));
            assert_eq!(system.sent(), [104]);
            Ok(((), 105, deaf()))
        })
        .unwrap();
        assert!(!stop_workers(life, &system, SHORT));
        assert_eq!(system.sent(), [104, 105]);
        for (registered, pid) in [(first, 104), (second, 105)] {
            system.end(pid);
            registered.ended();
        }
        assert!(stop_workers(life, &system, Duration::ZERO));
    }
    #[test]
    fn a_child_that_has_ended_is_not_asked_while_its_result_is_still_sent() {
        let (life, system) = (life(), Pretend::with(&[4321]));
        hold(life).admit().unwrap(); // the guard of the work, which goes on until the result was sent
        let registered = begin(life, &system, 4321).unwrap();
        let (tell, from) = tauri::async_runtime::channel(2);
        let mut events = Events {
            from,
            registered: Some(registered),
        };
        tauri::async_runtime::block_on(async {
            let ended = tauri_plugin_shell::process::TerminatedPayload {
                code: Some(0),
                signal: None,
            };
            tell.send(CommandEvent::Stdout(b"{}".to_vec()))
                .await
                .unwrap();
            tell.send(CommandEvent::Terminated(ended)).await.unwrap();
            events.recv().await;
            assert_eq!(hold(life).workers.len(), 1); // a word is not its end
            assert!(matches!(
                events.recv().await,
                Some(CommandEvent::Terminated(_))
            ));
        });
        // The number still runs, as another program's would. Nobody signals it.
        assert!(stop_workers(life, &system, Duration::ZERO));
        assert!(system.sent().is_empty());
        assert_eq!(hold(life).active, 1);
        assert_eq!(registered.ask(&system), Ok(Asked::Ended));
        assert!(system.sent().is_empty());
    }
    #[test]
    fn a_child_that_ends_while_another_one_is_asked_is_left_alone() {
        let life = life();
        let system = Pretend {
            ends: Some((11, 12)),
            ..Pretend::with(&[11, 12])
        };
        let first = begin(life, &system, 11).unwrap();
        begin(life, &system, 12).unwrap(); // its end was not heard yet
        assert!(!stop_workers(life, &system, SHORT));
        assert_eq!(system.sent(), [11]);
        system.end(11);
        first.ended();
        assert!(stop_workers(life, &system, Duration::ZERO));
    }
    #[test]
    fn a_person_and_the_end_of_the_app_ask_a_child_once_between_them() {
        let (life, system) = (life(), Pretend::with(&[7]));
        let child = begin(life, &system, 7).unwrap();
        assert_eq!(child.ask(&system), Ok(Asked::Now)); // Stop, and then the end
        assert!(!stop_workers(life, &system, SHORT));
        assert_eq!(system.sent(), [7]);

        let (life, system) = (self::life(), Pretend::with(&[8]));
        let child = begin(life, &system, 8).unwrap();
        assert!(!stop_workers(life, &system, SHORT)); // the end, and then Stop
        assert_eq!(child.ask(&system), Ok(Asked::Before));
        assert_eq!(system.sent(), [8]);

        for _ in 0..50 {
            let (life, system) = (self::life(), Pretend::with(&[9]));
            let child = begin(life, &system, 9).unwrap();
            std::thread::scope(|scope| {
                scope.spawn(|| child.ask(&system));
                scope.spawn(|| stop_workers(life, &system, Duration::ZERO));
            });
            assert_eq!(system.sent(), [9]); // both at once
        }
    }
    #[test]
    fn a_request_that_failed_is_not_one_that_was_accepted() {
        let (life, system) = (life(), Pretend::with(&[7]));
        let child = begin(life, &system, 7).unwrap();
        *system.refuses.lock().unwrap() = 1;
        assert!(child.ask(&system).is_err());
        assert_eq!(child.ask(&system), Ok(Asked::Now));
        assert_eq!(child.ask(&system), Ok(Asked::Before));
        assert_eq!(system.sent(), [7, 7]);

        // The end of the app tries again too, and not at every look.
        let (life, system) = (self::life(), Pretend::with(&[8]));
        begin(life, &system, 8).unwrap();
        *system.refuses.lock().unwrap() = 1;
        assert!(!stop_workers(life, &system, ASK_AGAIN / 2));
        assert_eq!(system.sent(), [8]);
        assert!(!stop_workers(life, &system, ASK_AGAIN));
        assert_eq!(system.sent(), [8, 8]);
    }
    #[test]
    fn the_last_wait_is_for_a_check_in_this_process_too_and_ends_with_the_last_of_them() {
        let (life, system) = (life(), Pretend::default());
        system.busy.store(true, std::sync::atomic::Ordering::SeqCst);
        assert!(!stop_workers(life, &system, Duration::ZERO));
        let began = Instant::now();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(SHORT);
                system
                    .busy
                    .store(false, std::sync::atomic::Ordering::SeqCst);
            });
            assert!(stop_workers(life, &system, LONG));
        });
        assert!(began.elapsed() < LONG / 2);
    }
    #[test]
    fn a_start_that_fails_is_not_waited_for() {
        let (life, system) = (life(), Pretend::default());
        let failed = start_in(life, &system, || -> Result<((), u32, Latch), String> {
            Err("no such program".into())
        });
        assert!(failed.is_err_and(|words| words == "no such program"));
        assert!(stop_workers(life, &system, Duration::ZERO));
    }
    #[test]
    fn the_word_is_there_before_the_signal_and_is_said_once() {
        let life = life();
        let said = Arc::new(Mutex::new(Vec::new()));
        struct Order(Arc<Mutex<Vec<&'static str>>>);
        impl System for Order {
            fn ours(&self, _pid: u32) -> bool {
                true
            }
            fn ask(&self, _pid: u32) -> Result<(), String> {
                self.0.lock().unwrap().push("signal");
                Ok(())
            }
            fn busy(&self) -> bool {
                false
            }
        }
        let system = Order(said.clone());
        let pipe = said.clone();
        let latch = Box::new(move || pipe.lock().unwrap().push("word"));
        let (_, _, child) = start_in(life, &system, || Ok(((), 7, latch as Latch))).unwrap();
        assert!(!stop_workers(life, &system, SHORT));
        assert_eq!(child.ask(&system), Ok(Asked::Before));
        assert_eq!(*said.lock().unwrap(), ["word", "signal"]);
    }
    #[test]
    fn a_child_that_was_asked_is_not_yet_one_that_said_that_it_stops() {
        let (life, system) = (life(), Pretend::with(&[7]));
        let registered = begin(life, &system, 7).unwrap();
        let (tell, from) = tauri::async_runtime::channel(4);
        let mut events = Events {
            from,
            registered: Some(registered),
        };
        assert_eq!(registered.ask(&system), Ok(Asked::Now));
        assert_eq!(registered.ask(&system), Ok(Asked::Before));
        tauri::async_runtime::block_on(async {
            for line in ["another line", STOP_HEARD] {
                tell.send(CommandEvent::Stderr(line.into())).await.unwrap();
            }
            events.recv().await;
            assert_eq!(registered.ask(&system), Ok(Asked::Before));
            events.recv().await;
        });
        assert_eq!(registered.ask(&system), Ok(Asked::Stopping));
        assert!(!stop_workers(life, &system, ASK_AGAIN + SHORT)); // its cleaning up takes a while
        assert_eq!(system.sent(), [7]);
        system.end(7);
        assert!(stop_workers(life, &system, Duration::ZERO));
    }
    #[cfg(unix)]
    #[test]
    fn a_real_child_is_ours_until_it_was_waited_for_and_is_asked_with_sigint() {
        use std::os::unix::process::ExitStatusExt;
        let life = life();
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        let (_, _, registered) = start_in(life, &Os, || Ok(((), pid, deaf()))).unwrap();
        assert!(Os.ours(pid));
        assert!(!Os.ours(std::process::id())); // this program is not a child of itself
        assert!(!stop_workers(life, &Os, Duration::ZERO));
        // Looking took nothing away: the one who waits still learns how it ended.
        assert_eq!(child.wait().unwrap().signal(), Some(libc::SIGINT));
        assert!(!Os.ours(pid));
        assert_eq!(registered.ask(&Os), Ok(Asked::Before));
        assert!(stop_workers(life, &Os, Duration::ZERO)); // its end was not told, and is seen all the same
        assert_eq!(registered.ask(&Os), Ok(Asked::Ended));
    }
    #[test]
    fn idle_window_close_fences_admission_before_destroying_the_window() {
        let mut state = Lifecycle::default();
        assert_eq!(state.close_action(), CloseAction::Close);
        assert!(state.admit().is_err());
        let mut busy = Lifecycle::default();
        busy.admit().unwrap();
        assert_eq!(busy.close_action(), CloseAction::Block);
        assert!(!busy.exiting);
    }
    #[test]
    fn closing_only_hides_with_both_preference_and_actual_tray() {
        let mut state = Lifecycle::default();
        assert!(!state.can_hide());
        state.keep_running = true;
        assert!(!state.can_hide());
        state.tray_available = true;
        assert!(state.can_hide());
    }
    #[test]
    fn preference_roundtrip_defaults_off_and_rejects_corruption() {
        let dir =
            std::env::temp_dir().join(format!("infergrade-background-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        assert!(!read_preference(&path).unwrap());
        write_preference(&path, true).unwrap();
        assert!(read_preference(&path).unwrap());
        write_preference(&path, false).unwrap();
        assert!(!read_preference(&path).unwrap());
        fs::write(&path, b"bad").unwrap();
        assert!(read_preference(&path).is_err());
        let _ = fs::remove_dir_all(dir);
    }
}
