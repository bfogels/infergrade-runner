"""The listener's side of the hold after a program that a model wrote may have been left running (`cleanup_hold`).

It holds jobs of every kind, so the listener asks here before each job, also where it takes no capability index jobs and
where the folder for their models is away.
"""

from pathlib import Path
from typing import Any, Callable

from infergrade import cleanup_hold, experimental_jobs
from infergrade import public_harness as lane

ENDED = "the hold has ended: benchmarks are taken again"


class Hold:
    """`queue` is the one that index jobs come from, where there is one: a job of it can have left something that no disk has taken yet."""

    def __init__(self, state: Path, say: Callable[[str], None], queue: Any = None) -> None:
        self.state, self.say, self.queue = state, say, queue
        self.seldom = experimental_jobs.Seldom(say)
        self.was_on = False

    def unwritten(self) -> bool:
        """Whether this process alone knows of it. Each question tries to write it down once more: only then can a person end it."""
        left = self.queue.left if self.queue is not None else None
        if left is None:
            return False
        if cleanup_hold.keep(left):
            self.queue.left = None
            return False
        return True

    def on(self) -> bool:
        """Whether nothing may start. It says why, seldom, and says when that has ended."""
        if self.unwritten():
            line = cleanup_hold.unwritten_in_words(self.queue.left)
        elif cleanup_hold.present(self.state, lane.default_cache()):
            line = cleanup_hold.in_words(self.state, lane.default_cache())
        else:
            if self.was_on:
                self.was_on = False
                self.seldom.last.clear()
                self.say(ENDED)
            return False
        self.was_on = True
        self.seldom(line)
        return True
