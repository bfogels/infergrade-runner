"""A request to stop that waits until the listener is ready to read it, and the end of the program that started it.

A signal is heard once or not at all: one that comes while Python still starts can be lost, and the listener would then take
jobs for an app that has left. So the desktop app also writes to the listener's stdin, whose pipe keeps the word, and the system
closes that pipe when the app is gone, however it went. The listener looks before it registers and before each claim.

This is only for a program that asks for it with ENV. Without that, nothing here does anything: stdin is not touched, no
signal is handled and `pause` is `time.sleep`.
"""
import contextlib
import os
import signal
import sys
import threading
import time
from typing import Any

ENV = "INFERGRADE_STOP_ON_STDIN"  # the desktop app sets it for whatever it starts (background.rs)
HEARD = "asked to stop: no new job is taken"  # the app looks for this very line


class Latch:
    def __init__(self) -> None:
        self.wanted = False
        self.began = False
        self.interrupted = False  # a SIGINT was heard outside a benchmark
        self._stop = threading.Event()

    def take_from_environment(self) -> None:
        """Out of the environment, so that no program that Runner starts takes its own stdin for this."""
        self.wanted = os.environ.pop(ENV, "") == "1" or self.wanted

    def begin(self) -> None:
        """For a command that goes on until somebody stops it. In the main thread, before anything else is started."""
        if not self.wanted or self.began:
            return
        self.began = True
        # The pipe is this process's alone: a program that inherited it could read the word away.
        pipe = os.dup(0)
        nothing = os.open(os.devnull, os.O_RDONLY)
        os.dup2(nothing, 0)
        os.close(nothing)
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            signal.signal(signal.SIGINT, self._interrupted)
        threading.Thread(target=self._listen, args=(pipe,), daemon=True).start()

    def _interrupted(self, number: int, frame: Any) -> None:
        self.interrupted = True
        signal.default_int_handler(number, frame)

    def _listen(self, pipe: int) -> None:
        word = b""
        with contextlib.suppress(OSError):
            word = os.read(pipe, 1)
        self._stop.set()
        with contextlib.suppress(OSError, ValueError, AttributeError):  # the app may be gone. Not sys.stderr, which a benchmark can have caught
            print(HEARD, file=sys.__stderr__, flush=True)
        if not word and not self.interrupted:
            # Nobody is left to send the signal that comes with the word. With the word it is on its way, and a second one could cut a cleanup short.
            signal.raise_signal(signal.SIGINT) if os.name == "nt" else os.kill(os.getpid(), signal.SIGINT)

    def check(self) -> None:
        """Before something new begins. Whoever holds a job finishes with it first, and does not ask here."""
        if self._stop.is_set():
            if threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, signal.SIG_IGN)  # the signal may still come, and this is its answer already
            raise KeyboardInterrupt

    def pause(self, seconds: float) -> None:
        """`time.sleep` that ends with a request to stop."""
        if not self.began:
            time.sleep(seconds)
            return
        self._stop.wait(seconds)
        self.check()


LATCH = Latch()
