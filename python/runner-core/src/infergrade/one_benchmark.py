"""One benchmark at a time on this machine.

Every experimental lane holds benchmark.lock while it measures. A job from the Hub's normal queue
holds it too. Without that, each could slow the other down and still look like a clean measurement.
A run that a person starts directly shares it with other such runs only.
"""

import contextlib
import time
from typing import Callable, Iterator, Optional

from infergrade.process_locks import file_lock
from infergrade.public_harness import default_cache

BUSY = "Another benchmark is running on this machine."
_LOOK_AGAIN_SECONDS = 15.0
_MOST_UNCONFIRMED = 20  # looks at a free machine without an answer from Hub, 5 to 15 minutes


class Busy(RuntimeError):
    """A run that a person starts directly cannot start now."""


class Unconfirmed(Exception):
    """The machine is free, but nobody confirms that the job that waited may still run."""


@contextlib.contextmanager
def _lock(shared: bool = False) -> Iterator[Optional[str]]:
    """Yield None while holding the lock, or the reason why it could not be taken.

    A lock that cannot be opened counts as taken: a measurement that opened it earlier may still hold it.
    """
    with contextlib.ExitStack() as stack:
        obstacle = None
        try:
            folder = default_cache()
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            stack.enter_context(file_lock(folder / "benchmark.lock", shared=shared, blocking=False, busy_message=BUSY))
        except (OSError, RuntimeError) as error:
            obstacle = BUSY if str(error) == BUSY else (
                "Runner cannot check whether another benchmark is running (%s). "
                "Check benchmark.lock in the harness cache folder." % type(error).__name__
            )
        yield obstacle


def obstacle() -> Optional[str]:
    """Say why no job can start now, or None. Lets go of the lock at once, so a measurement can still start."""
    with _lock() as reason:
        return reason


@contextlib.contextmanager
def by_hand() -> Iterator[None]:
    """For a run that a person starts directly: refuse beside a measurement or a Hub job, and keep both from starting.

    Several such runs may still share the machine, for example one per card.
    """
    with _lock(shared=True) as reason:
        if reason:
            raise Busy("%s Start this one again when it has finished." % reason if reason == BUSY else reason)
        yield


@contextlib.contextmanager
def alone(claim_holds: Callable[[str], bool]) -> Iterator[None]:
    """Hold the lock, after waiting for it if necessary.

    `claim_holds` is called with the reason every few seconds, and again before a job that waited may start.
    It says whether Hub just confirmed the claim, and raises if the claim is lost. The wait for another benchmark
    has no limit. The wait for a confirmation on a free machine has one.
    """
    waited, unconfirmed = False, 0
    while True:
        with _lock() as reason:
            if reason is None:
                if not waited or claim_holds("The other benchmark has finished."):
                    yield
                    return
                unconfirmed += 1
        if reason is not None and claim_holds(reason):
            unconfirmed = 0
        if unconfirmed >= _MOST_UNCONFIRMED:
            raise Unconfirmed()
        waited = True
        time.sleep(_LOOK_AGAIN_SECONDS)
