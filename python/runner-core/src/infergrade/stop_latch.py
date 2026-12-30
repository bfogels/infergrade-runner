"""A request to stop that waits until the listener is ready to read it, and the end of the program that started it.

A signal is heard once or not at all: one that comes while Python still starts can be lost, and the listener would then take
jobs for an app that has left. So the desktop app also writes to the listener's stdin, whose pipe keeps the word, and the system
closes that pipe when the app is gone, however it went. The listener looks before it registers and before each claim.

Nobody takes the word out of the pipe, so each look finds what is true at that moment, in whichever thread it is made. The
thread that waits beside the listener ends its pauses and its running benchmark. That nothing new begins does not depend on it.

This is only for a program that asks for it with ENV. Without that, nothing here does anything: stdin is not touched, no
signal is handled and `pause` is `time.sleep`.
"""
import contextlib
import os
import select
import signal
import sys
import threading
import time
from typing import Any, Optional

ENV = "INFERGRADE_STOP_ON_STDIN"  # the desktop app sets it for whatever it starts (background.rs)
HEARD = "asked to stop: no new job is taken"  # the app looks for this very line
PEEK_SECONDS = 0.1  # between two looks of the waiting thread on Windows


def _waiting(pipe: int) -> Optional[int]:
    """How many bytes wait in the pipe, or None where nobody is at its other end any more. It never waits and takes nothing out.

    What is no pipe, or is closed, can bring no word, so it counts as a pipe whose other end is gone: whoever set ENV promised one.
    """
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD, wintypes.LPDWORD, wintypes.LPDWORD]
        peek.restype = wintypes.BOOL
        count = wintypes.DWORD()
        try:
            return count.value if peek(msvcrt.get_osfhandle(pipe), None, 0, None, ctypes.byref(count), None) else None
        except OSError:
            return None
    import fcntl
    import termios

    try:
        if not select.select([pipe], [], [], 0)[0]:
            return 0
        return int.from_bytes(fcntl.ioctl(pipe, termios.FIONREAD, bytes(4)), sys.byteorder) or None  # an end can be read too, and has no bytes
    except (OSError, ValueError):
        return None


class Latch:
    def __init__(self) -> None:
        self.wanted = False
        self.began = False
        self.interrupted = False  # a SIGINT was heard outside a benchmark
        self._stop = threading.Event()
        self._pipe = -1
        self._said = threading.Lock()  # taken by the one that says HEARD, and kept

    def take_from_environment(self) -> None:
        """Out of the environment, so that no program that Runner starts takes its own stdin for this."""
        self.wanted = os.environ.pop(ENV, "") == "1" or self.wanted

    def begin(self) -> None:
        """For a command that goes on until somebody stops it. In the main thread, before anything else is started.

        What is in the pipe already ends the command here, before a thread is started."""
        if not self.wanted or self.began:
            return
        self.began = True
        with contextlib.suppress(OSError):  # closed: `_waiting` says what that means
            # The pipe is this process's alone: a program that inherited it could read the word away.
            self._pipe = os.dup(0)
            nothing = os.open(os.devnull, os.O_RDONLY)
            os.dup2(nothing, 0)
            os.close(nothing)
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            signal.signal(signal.SIGINT, self._interrupted)
        self.check()
        threading.Thread(target=self._listen, args=(self._pipe,), daemon=True).start()

    def _interrupted(self, number: int, frame: Any) -> None:
        self.interrupted = True
        signal.default_int_handler(number, frame)

    def _heard(self) -> None:
        self._stop.set()
        if self._said.acquire(blocking=False):
            with contextlib.suppress(OSError, ValueError, AttributeError):  # the app may be gone. Not sys.stderr, which a benchmark can have caught
                print(HEARD, file=sys.__stderr__, flush=True)

    def _listen(self, pipe: int) -> None:
        while _waiting(pipe) == 0:
            if os.name == "nt":  # a read that waits there would keep every look waiting behind it
                self._stop.wait(PEEK_SECONDS)
            else:
                with contextlib.suppress(OSError, ValueError):
                    select.select([pipe], [], [])
        self._heard()
        if _waiting(pipe) is None and not self.interrupted:
            # Nobody is left to send the signal that comes with the word. With the word it is on its way, and a second one could cut a cleanup short.
            signal.raise_signal(signal.SIGINT) if os.name == "nt" else os.kill(os.getpid(), signal.SIGINT)

    def check(self) -> None:
        """Before something new begins. Whoever holds a job finishes with it first, and does not ask here.

        It looks for itself: the thread may not have had its turn yet."""
        if self.began and _waiting(self._pipe) != 0:
            self._heard()
        if self._stop.is_set():
            self.interrupted = True
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, signal.SIG_IGN)  # the signal may still come, and this is its answer already
            raise KeyboardInterrupt

    def pause(self, seconds: float) -> None:
        """`time.sleep` that ends with a request to stop."""
        if not self.began:
            time.sleep(seconds)
            return
        self.check()
        self._stop.wait(seconds)
        self.check()


LATCH = Latch()
