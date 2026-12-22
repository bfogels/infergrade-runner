"""One benchmark at a time on this machine.

Every experimental lane holds benchmark.lock while it measures. A job from the Hub's normal queue
holds it too. Without that, each could slow the other down and still look like a clean measurement.
"""

import contextlib
import time
from typing import Callable, Iterator, Optional

from infergrade.process_locks import file_lock
from infergrade.public_harness import default_cache

BUSY = "Another benchmark is running on this machine."
_LOOK_AGAIN_SECONDS = 15.0


@contextlib.contextmanager
def _lock() -> Iterator[Optional[str]]:
    """Yield None while holding the lock, or the reason why it could not be taken.

    A lock that cannot be opened counts as taken: a measurement that opened it earlier may still hold it.
    """
    with contextlib.ExitStack() as stack:
        obstacle = None
        try:
            folder = default_cache()
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            stack.enter_context(file_lock(folder / "benchmark.lock", blocking=False, busy_message=BUSY))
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
def alone(claim_holds: Callable[[str], bool]) -> Iterator[None]:
    """Hold the lock, after waiting for it if necessary.

    `claim_holds` is called with the reason every few seconds, and again before a job that waited may start.
    It says whether Hub just confirmed the claim, and raises if the claim is lost.
    """
    waited = False
    while True:
        with _lock() as reason:
            if reason is None and (not waited or claim_holds("The other benchmark has finished.")):
                yield
                return
        if reason is not None:
            claim_holds(reason)
        waited = True
        time.sleep(_LOOK_AGAIN_SECONDS)
