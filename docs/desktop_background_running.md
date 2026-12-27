# Desktop background running

The Settings background toggle is opt-in and saved only on this machine. A real Tauri tray must be created before closing can hide the window. Show Runner reopens it; Quit Runner and OS exit requests are refused while the listener, local check, runtime installation, starter download or upload still has native work ownership. An idle close atomically fences new work before destroying the window. A failed tray or preference write leaves the honest unavailable/error state visible.

Stop listening confirms interruption, sends SIGINT to the Unix sidecar that execs Python, or stops the Windows sidecar process tree (including its existing kill-on-close job). Native supervision and exit admission remain held until the requested PID terminates. Stop fences restart, retains handles on failure, waits at most 30 seconds and reports an unconfirmed stop rather than quitting. PID-tagged events cannot clear a newer listener. Disconnect honors canceled Stop. Capability server startup now cleans up on KeyboardInterrupt as well as ordinary exceptions.

Uses the [Tauri native tray API](https://v2.tauri.app/learn/system-tray/) and existing shell supervision. Linux desktop tray availability depends on the running desktop environment; initialization failure disables hiding rather than making an inaccessible background app.
