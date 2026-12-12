"""Public entry points for Hub-assigned work.

The listener claims jobs. A claimed job runs through the same local benchmark
engine as a standalone run, then reports its outcome to Hub.
"""

from .events import DESKTOP_EVENT_ENV, DESKTOP_EVENT_PREFIX
from .job import execute_run_job
from .listener import run_worker_loop, run_worker_once

__all__ = [
    "DESKTOP_EVENT_ENV",
    "DESKTOP_EVENT_PREFIX",
    "execute_run_job",
    "run_worker_loop",
    "run_worker_once",
]
