//! Native admission and exit guards: a hidden window must never be an orphaned job.
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager};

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

/// A process that works until it is done or told to stop, such as the listener.
struct Worker {
    pid: u32,
    asked: bool,
}

#[derive(Default)]
struct Lifecycle {
    active: usize,
    workers: Vec<Worker>,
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
            return Err("Runner is quitting. Reopen it before starting work.".into());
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
    /// Whether this one still has to be asked. A second signal could cut its cleaning up short.
    fn ask(&mut self, pid: u32) -> bool {
        self.workers
            .iter_mut()
            .find(|worker| worker.pid == pid)
            .is_some_and(|worker| !std::mem::replace(&mut worker.asked, true))
    }
}
fn lifecycle() -> &'static Mutex<Lifecycle> {
    static STATE: OnceLock<Mutex<Lifecycle>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(Lifecycle::default()))
}
pub(crate) struct WorkGuard {
    _lease: crate::cache_lease::ReadLease,
    exclusive: bool,
    worker: Option<u32>,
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
            worker: None,
        })
    }
    /// Names the process that this work is done by. It is asked to stop if the app has to end before it.
    pub(crate) fn done_by(&mut self, pid: u32) {
        if let Ok(mut state) = lifecycle().lock() {
            state.workers.push(Worker { pid, asked: false });
            self.worker = Some(pid);
        }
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
            worker: None,
        })
    }
}
impl Drop for WorkGuard {
    fn drop(&mut self) {
        if let Ok(mut state) = lifecycle().lock() {
            state.active = state.active.saturating_sub(1);
            if let Some(pid) = self.worker {
                state.workers.retain(|worker| worker.pid != pid);
            }
            if self.exclusive {
                state.exclusive = false;
            }
        }
    }
}
/// Somebody has asked this process to stop, so nobody asks it again when the app ends meanwhile.
pub(crate) fn asked_to_stop(pid: u32) {
    if let Ok(mut state) = lifecycle().lock() {
        state.ask(pid);
    }
}
/// On the way out, where nobody can refuse any more: each worker is asked to stop, so that a run goes back to the queue and its model
/// server ends. False if one was not done in time. It has been asked and ends by itself.
fn stop_workers(
    lifecycle: &Mutex<Lifecycle>,
    ask: impl Fn(u32) -> Result<(), String>,
    busy: impl Fn() -> bool,
    within: Duration,
) -> bool {
    let waiting = match lifecycle.lock() {
        Ok(mut state) => {
            state.exiting = true;
            let pids: Vec<u32> = state.workers.iter().map(|worker| worker.pid).collect();
            pids.into_iter()
                .filter(|pid| state.ask(*pid))
                .collect::<Vec<_>>()
        }
        Err(_) => return false,
    };
    for pid in waiting {
        let _ = ask(pid);
    }
    let until = Instant::now() + within;
    loop {
        if lifecycle.lock().is_ok_and(|state| state.workers.is_empty()) && !busy() {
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
    stop_workers(
        lifecycle(),
        crate::private_benchmark::interrupt,
        infergrade_runner_engine::native_run_active,
        until.saturating_duration_since(Instant::now()),
    );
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
    #[test]
    fn each_worker_is_asked_once_and_one_that_is_stopping_already_is_left_alone() {
        let worker = |pid| Worker { pid, asked: false };
        let state = Mutex::new(Lifecycle {
            workers: vec![worker(11), worker(12)],
            ..Default::default()
        });
        assert!(state.lock().unwrap().ask(12)); // somebody pressed Stop
        assert!(!state.lock().unwrap().ask(99));
        let asked = Mutex::new(Vec::new());
        let done = stop_workers(
            &state,
            |pid| {
                asked.lock().unwrap().push(pid);
                Ok(())
            },
            || false,
            Duration::from_millis(120),
        );
        assert!(!done); // neither has ended, and the wait does
        assert_eq!(*asked.lock().unwrap(), [11]);
        assert!(state.lock().unwrap().admit().is_err());
    }
    #[test]
    fn the_last_wait_ends_with_the_last_worker_and_does_not_begin_without_one() {
        let none = Mutex::new(Lifecycle::default());
        let long = Duration::from_secs(30);
        let began = Instant::now();
        let ask = |_| -> Result<(), String> { panic!("nobody is there to ask") };
        assert!(stop_workers(&none, ask, || false, long));
        assert!(!stop_workers(&none, ask, || true, Duration::ZERO)); // a check inside this process counts too
        let one = Mutex::new(Lifecycle {
            workers: vec![Worker {
                pid: 11,
                asked: false,
            }],
            ..Default::default()
        });
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(150));
                one.lock().unwrap().workers.clear(); // as when its guard goes
            });
            assert!(stop_workers(&one, |_| Ok(()), || false, long));
        });
        assert!(began.elapsed() < Duration::from_secs(10));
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
