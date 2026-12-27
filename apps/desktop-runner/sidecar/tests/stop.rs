//! The desktop app stops a run with SIGINT to the one process it started. That process must be Python
//! itself. A wrapper would end alone, and the run would go on with its model server while the app says it ended.
#![cfg(unix)]

use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::Duration;

// Stands in for Runner. It ends by itself after a while, so a failed test leaves nothing behind.
const RUNNER: &str = r#"
import os, signal, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.default_int_handler)
note = Path(os.environ["STOP_TEST_NOTE"])
try:
    end = time.time() + 15
    Path(str(note) + ".new").write_text(str(os.getpid()))
    os.replace(str(note) + ".new", note)
    while time.time() < end:
        time.sleep(0.05)
except KeyboardInterrupt:
    note.with_suffix(".end").write_text("stopped in order")
"#;

fn text_of(path: &Path) -> Option<String> {
    (0..200).find_map(|_| {
        sleep(Duration::from_millis(50));
        fs::read_to_string(path).ok()
    })
}

#[test]
fn stop_reaches_runner_for_every_command_that_the_desktop_stops() {
    let folder = std::env::temp_dir().join(format!("infergrade-stop-{}", std::process::id()));
    let package = folder.join("python/runner-core/src/infergrade");
    fs::create_dir_all(&package).expect("stand-in package");
    fs::write(package.join("__init__.py"), "").expect("stand-in package");
    fs::write(package.join("__main__.py"), RUNNER).expect("stand-in Runner");
    let mut problems = Vec::new();
    for command in [
        "start",
        "observe-runtime",
        "benchmark-local",
        "experimental-worker",
        "experimental-setup",
        "public-benchmark",
    ] {
        let note = folder.join(command);
        let mut child = Command::new(env!("CARGO_BIN_EXE_infergrade-sidecar"))
            .arg(command)
            .env("INFERGRADE_RUNNER_REPO", &folder)
            .env("STOP_TEST_NOTE", &note)
            .stdin(Stdio::null())
            .spawn()
            .expect("sidecar");
        let started = child.id().to_string();
        let python = text_of(&note).expect("the stand-in should start");
        let sent = Command::new("kill")
            .args(["-INT", &started])
            .status()
            .expect("kill");
        assert!(sent.success());
        child.wait().expect("the stopped process");
        if python != started {
            problems.push(format!(
                "{command}: Python was not the process that was stopped"
            ));
            let _ = Command::new("kill").arg(&python).status();
        } else if fs::read_to_string(note.with_extension("end"))
            .ok()
            .as_deref()
            != Some("stopped in order")
        {
            problems.push(format!("{command}: Python could not end in order"));
        }
    }
    let _ = fs::remove_dir_all(&folder);
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
