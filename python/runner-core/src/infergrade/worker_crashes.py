"""What a worker under launchd or systemd does after a crash, so that starting it again by itself is safe and has an end.

A process that crashes writes nothing. So the worker leaves a mark before it begins and takes it away when it ends in order.
A mark that is still there at the next start is a crash, and that start notes the time. There is one such file for the worker and
one in the folder of each job that it took. They hold times and nothing else.

The cleanup hold (`cleanup_hold.py`) comes before all of this. A crash can leave a program running that a model wrote, and
nobody was there to look for it. So the next start looks before anything else, and where such a program may still run
it holds the machine, exactly as a run that ended in order would have. Nothing here ends a hold.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import shlex
import time
from typing import Iterator, List, Optional

from . import capability_index_job as index_job, cleanup_hold, public_harness as lane, public_harness_sandbox as sandbox
from .atomic_json import write_json_atomic

NAME = "crashes.json"
MOST, WINDOW_SECONDS = 5, 2 * 3600.0  # after five crashes within two hours the worker stays down
MOST_FOR_A_JOB = 2
JOB_REASON = "this job ended its worker abruptly twice, so it is not started a third time"


class TooMany(RuntimeError):
    """It crashed too often. A person has to look."""


class Tally:
    """The crashes of one thing: of the worker, or of one job."""

    def __init__(self, folder: Path) -> None:
        self.path = folder / NAME

    def _read(self) -> dict:
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
            return {"running": found["running"] is True, "at": [float(at) for at in found["at"]]}
        except (OSError, ValueError, KeyError, TypeError):
            return {"running": False, "at": []}

    def _write(self, running: bool, at: List[float]) -> None:
        write_json_atomic(str(self.path), {"running": running, "at": at[-20:]}, durable=True)

    def look(self) -> List[float]:
        """When it crashed. A mark that was left counts as a crash now, and only once."""
        found = self._read()
        if found["running"]:
            found["at"].append(time.time())
            self._write(False, found["at"])
        return found["at"]

    def recent(self) -> List[float]:
        return [at for at in self.look() if abs(time.time() - at) < WINDOW_SECONDS]

    def left(self) -> bool:
        return self._read()["running"]

    def begin(self) -> None:
        self._write(True, self.look())

    def end(self) -> None:
        """It ended in order. That it crashed before stays noted."""
        with contextlib.suppress(OSError):
            self._write(False, self._read()["at"])

    @contextlib.contextmanager
    def around(self) -> Iterator[None]:
        """A stop and a refusal end in order. Any other error ends the worker as a crash does, and the mark stays."""
        self.begin()
        try:
            yield
        except (KeyboardInterrupt, RuntimeError):
            self.end()
            raise
        self.end()


def allow_start(state: Path) -> None:
    if len(Tally(state).recent()) >= MOST:
        raise TooMany("the worker crashed %d times within two hours, so it stays down and takes no job. Look for the reason in the lines above. Then start it again: "
                      "either two hours after the crashes, or after infergrade experimental-worker --clear-crashes --state %s" % (MOST, shlex.quote(str(state.resolve()))))


def clear(state: Path) -> int:
    """How many it forgets. Those of a job stay: it is failed after the second one."""
    known = len(Tally(state).look())
    with contextlib.suppress(FileNotFoundError):
        (state / NAME).unlink()
    return known


def _may_still_run(folder: Path) -> Optional[lane.CleanupUnconfirmed]:
    """What the crash of this job left: a program that still runs, one that nobody can look for, or None."""
    record, key = folder / "index" / "index-run.json", index_job.index_run().UNSETTLED
    notes = index_job.left_running(record, key)
    if notes and not cleanup_hold.cleared(folder, record):  # the run noted it and crashed before the hold was written
        return index_job._unconfirmed(notes, key)
    pids: List[int] = []
    try:
        for noted in sorted(folder.rglob(sandbox.PLACE)):  # there only while programs are tested, or if that was cut short
            pids += sandbox.left_by_a_killed_pass(noted.parent)
    except (lane.HarnessError, OSError) as error:
        return lane.CleanupUnconfirmed("the worker crashed while a program that the model wrote was tested, and Runner cannot tell whether it still runs (%s)" % error, pids)
    if pids:
        return lane.CleanupUnconfirmed("the worker crashed while a program that the model wrote was tested, and it still runs: PID %s" % ", ".join(map(str, sorted(set(pids)))), sorted(set(pids)))
    return None


def hold_if_needed(state: Path, cache: Path) -> None:
    """Before a job is taken: look at every job that crashed, and hold the machine if something of it may still run.

    The mark of a job stays until this look is done and the hold is on the disk, so a crash in the middle of it loses nothing.
    """
    for mark in sorted(state.glob("*/" + NAME)):
        folder, tally = mark.parent, Tally(mark.parent)
        if not tally.left():
            continue
        found = _may_still_run(folder)
        if found:
            claim, finished = "", (folder / "result.json").is_file()
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                claim = "" if finished else str(lane._load(state / "claim.json")["claim_id"])  # with it, the Hub hears that the job failed
            if not cleanup_hold.write(state, cache, folder.name, claim, str(found), found.pids):
                raise OSError("a program that a model wrote may still run, and the hold could not be written")
            if not finished:
                write_json_atomic(str(folder / "failed.json"), {"reason": cleanup_hold.REASON}, durable=True)
        tally.look()


def give_up(folder: Path) -> None:
    """A job that crashed too often gets its failure here, and is then told to the Hub like any other. A finished result is still sent."""
    if len(Tally(folder).look()) >= MOST_FOR_A_JOB and not (folder / "result.json").is_file() and not (folder / "failed.json").is_file():
        write_json_atomic(str(folder / "failed.json"), {"reason": JOB_REASON}, durable=True)
