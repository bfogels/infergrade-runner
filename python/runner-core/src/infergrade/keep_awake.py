"""Keep this computer awake while a job runs, and as far around it as its owner chose.

Only against the sleep that comes from idleness: the screen still goes dark, and a person who puts the computer to sleep, closes the
lid of a laptop or lets its battery run out still gets sleep. Nothing is installed. The system's own tool does it on macOS
(`caffeinate`) and Linux (`systemd-inhibit`), and a documented call on Windows.

It cannot outlive the process that asked. On macOS and Linux the tool itself waits for this process's id and ends with it, also where
the process is killed and no cleanup of ours runs. On Windows the request belongs to the thread that made it, and ends with that.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable, List, Optional

CAFFEINATE = "/usr/bin/caffeinate"
JOB, QUEUE, ALWAYS = MODES = ("job", "queue", "always")
# How long QUEUE waits for the next job. A worker looks every 15 seconds, or every minute where the machine is busy. So this is at least
# thirty looks, and as long as an index run itself waits for a busy machine. After that nobody can say that a job is expected.
QUEUE_SECONDS = 1800.0
_CONTINUOUS, _SYSTEM_REQUIRED = 0x80000000, 0x00000001  # SetThreadExecutionState. Without ES_DISPLAY_REQUIRED the screen may sleep


def tool(pid: int) -> Optional[List[str]]:
    """The command that holds this system awake until the process with this id has ended, or None where there is none."""
    if sys.platform == "darwin":
        return [CAFFEINATE, "-i", "-w", str(pid)] if os.access(CAFFEINATE, os.X_OK) else None
    if sys.platform.startswith("linux"):
        inhibit, tail = shutil.which("systemd-inhibit"), shutil.which("tail")
        # Only `idle`: to block every sleep needs more rights than a user has over SSH, and is not wanted.
        return [inhibit, "--what=idle", "--mode=block", "--who=InferGrade Runner", "--why=a benchmark is running",
                tail, "--pid=%d" % pid, "-f", "/dev/null"] if inhibit and tail else None
    return None


def _windows() -> Any:
    import ctypes

    call = ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    call.argtypes, call.restype = [ctypes.c_uint32], ctypes.c_uint32
    return call


def in_words(mode: Optional[str], during: Optional[str] = None) -> str:
    """What to expect on this computer, for a line at the start."""
    still = "If it goes to sleep, the work stands still until it wakes up"
    during = during or {JOB: "while a job runs, and not between jobs", ALWAYS: "for as long as the worker runs"}.get(
        str(mode), "while a job runs, and for %d minutes after a job or the start while it waits for the next one" % (QUEUE_SECONDS / 60))
    if not mode:
        return "does not keep this computer awake. " + still
    if sys.platform == "darwin":
        if tool(0):
            return "keeps this Mac awake %s, also on battery. A closed lid, Sleep in the Apple menu and an empty battery still put it to sleep" % during
    elif sys.platform.startswith("linux"):
        if tool(0):
            return "asks systemd to keep this computer awake %s. A closed lid, and a desktop that does not ask systemd, can still put it to sleep" % during
    elif sys.platform == "win32":
        return "keeps this computer awake %s. A closed lid, Sleep in the Start menu and an empty battery still put it to sleep" % during
    return "cannot keep this computer awake: the system's own tool for it is not here. " + still


class Awake:
    """`with` it, the computer is held awake for a job. It can be used again for the next one, and it never fails one.

    A worker also calls `begin` when it starts, `wait` for every pause and `release` at its end. They make the difference between the modes.
    """

    def __init__(self, mode: Optional[str] = JOB, say: Callable[[str], None] = lambda line: None) -> None:
        self.mode, self.on, self.say = mode, bool(mode), say
        self._until: Optional[float] = None  # QUEUE: when it lets go if no job came
        self._holder: Optional[subprocess.Popen] = None
        self._call: Any = None

    def __enter__(self) -> "Awake":
        self._until = None
        self.take()
        return self

    def __exit__(self, *_error: Any) -> None:
        if self.mode == QUEUE:
            self._until = time.monotonic() + QUEUE_SECONDS
        elif self.mode != ALWAYS:
            self.release()

    def begin(self) -> None:
        if self.mode in (QUEUE, ALWAYS):
            self.__enter__()
            self.__exit__()

    def wait(self, seconds: float) -> None:
        """A pause of the worker, in which QUEUE lets go when its time has come."""
        if self._until is not None and self._until - time.monotonic() <= seconds:
            first = max(0.0, self._until - time.monotonic())
            time.sleep(first)
            self.release()
            seconds -= first
        time.sleep(seconds)

    @property
    def held(self) -> bool:
        return self._call is not None or self._holder is not None and self._holder.poll() is None

    def take(self) -> None:
        if not self.on or self.held:
            return
        self.release()
        try:
            if sys.platform == "win32":
                call = _windows()
                self._call = call if call(_CONTINUOUS | _SYSTEM_REQUIRED) else None
            else:
                command = tool(os.getpid())
                if command:
                    # A session of its own: a Ctrl-C in the terminal ends the job in order, which can take a minute. No environment: it needs none.
                    self._holder = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={}, start_new_session=True)
                    self._holder.wait(0.3)  # it ends at once where the system refuses it
        except subprocess.TimeoutExpired:
            return
        except (OSError, AttributeError):
            pass
        if not self.held:
            self.on = False  # said once, and not tried again before every job
            self.say("this computer could not be kept awake. If it goes to sleep, the work stands still until it wakes up")

    def release(self) -> None:
        self._until = None
        call, self._call = self._call, None
        if call is not None:
            call(_CONTINUOUS)
        holder, self._holder = self._holder, None
        if holder is None or holder.poll() is not None:
            return
        for number in (signal.SIGTERM, signal.SIGKILL):  # with what it started, which is in its session and nothing else
            try:
                os.killpg(holder.pid, number)
            except OSError:  # it has ended
                pass
            try:
                holder.wait(5)
                return
            except subprocess.TimeoutExpired:
                continue
