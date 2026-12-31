"""The hold on this machine's experimental worker after a program that a model wrote may have been left running.

Runner stops with `public_harness.CleanupUnconfirmed` where it cannot tell whether everything of such a program has ended.
What is left takes the processors and memory of whatever runs next, so the worker takes no job of any type until a person
has looked and ended the hold: `infergrade experimental-worker --clear-hold`. Nothing else ends it, no restart and no wait.

The hold is a file, written twice: in the worker's state folder, and in the benchmark cache, which all workers of one user
share and where they see each other's benchmark lock. Either one holds. A file that cannot be read holds too.
It has PIDs and folders in it and stays on this machine. The Hub gets REASON and nothing else.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shlex
import time
from typing import Any, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .atomic_json import write_json_atomic
from .process_locks import file_lock

NAME = "cleanup-hold.json"
LOCK = "cleanup-hold.lock"  # beside it. A file of a hold is written, and compared and ended, only by whoever has the lock of its folder
LOCK_SECONDS = 10.0  # how long to wait for one. The other side needs a moment, not longer
CLEARED = "cleanup-cleared.json"  # in a job's folder: the digest of the run record that the person had in front of them
REASON = "a program that the model wrote may still be running on this machine, and its worker takes no job until a person has checked there"


def _digest(record: Path) -> Optional[str]:
    try:
        return hashlib.sha256(record.read_bytes()).hexdigest()
    except OSError:
        return None


def _files(state: Path, cache: Path) -> List[Path]:
    return list(dict.fromkeys(folder.resolve() / NAME for folder in (state, cache)))


def present(state: Path, cache: Path) -> bool:
    return any(path.exists() or path.is_symlink() for path in _files(state, cache))


class Snapshot(NamedTuple):
    """What is on hold, from one reading of each file. What a person is told, what they confirm and what then ends are all made from one of
    these, so that they cannot be of different moments."""
    state: Path
    files: Tuple[Path, ...]  # those that were there
    records: Tuple[Mapping[str, Any], ...]  # what left something behind, each once
    runs: Tuple[Optional[str], ...]  # for each, the digest of its job's run record
    unreadable: Tuple[Tuple[str, str], ...]  # a file that has something else in it than whole records, and the digest of that

    @property
    def held(self) -> bool:
        return bool(self.files)

    @property
    def name(self) -> str:
        """A short name for exactly this. Another record gives another name, also one with the same PIDs."""
        parts = [json.dumps([one, run], sort_keys=True) for one, run in zip(self.records, self.runs)] + [json.dumps(one) for one in self.unreadable]
        return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()[:16]

    def words(self) -> str:
        """Why nothing is started, and exactly what to do. For this machine's own output only: it names PIDs and folders."""
        more = " %d record%s of it cannot be read, so look for other programs that a model wrote too." % (len(self.unreadable), "" if len(self.unreadable) == 1 else "s") if self.unreadable else ""
        return "%s.%s Then end the hold with: infergrade experimental-worker --clear-hold %s --state %s" % (
            what_may_run(self.records), more, self.name, shlex.quote(str(self.state.resolve())))


class Changed(RuntimeError):
    """What is on hold is not what the person was shown. `now` is what it is."""

    def __init__(self, now: Snapshot) -> None:
        super().__init__("what is on hold has changed since it was shown, so nothing was ended")
        self.now = now


def _parsed(raw: Optional[bytes]) -> Tuple[List[Dict[str, Any]], bool]:
    """The records in a file, and whether that is all that it has in it."""
    try:
        held = json.loads((raw or b"").decode("utf-8"))["holds"]
        found = [one for one in held if isinstance(one, dict)]
        return found, bool(found) and len(found) == len(held)
    except (ValueError, KeyError, TypeError):
        return [], False


def _read(path: Path) -> Tuple[bool, Optional[bytes]]:
    """Whether there is such a file, and what is in it, or None where it cannot be read."""
    try:
        return True, path.read_bytes()
    except (FileNotFoundError, NotADirectoryError):
        return path.is_symlink(), None
    except OSError:
        return True, None


def _look(state: Path, cache: Path) -> Snapshot:
    """Each file is read once. One that a record names is read too: a job of another state folder is held in that folder as well."""
    paths, files, records, unreadable = _files(state, cache), [], [], []
    for path in paths:  # it grows while it is read
        there, raw = _read(path)
        if not there:
            continue
        files.append(path)
        found, whole = _parsed(raw)
        if not whole:
            unreadable.append((str(path), "not read" if raw is None else hashlib.sha256(raw).hexdigest()))
        for one in found:
            if one not in records:
                records.append(one)
            with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
                paths += [more for more in _files(Path(one["state"]), Path(one["cache"])) if more not in paths]
    runs = [_digest(folder / "index" / "index-run.json") if folder else None for folder in map(_job_folder, records)]
    return Snapshot(state, tuple(files), tuple(records), tuple(runs), tuple(unreadable))


def _job_folder(one: Mapping[str, Any]) -> Optional[Path]:
    try:
        return Path(one["state"]) / one["job_id"]
    except (KeyError, TypeError):
        return None


@contextlib.contextmanager
def _locked(folders: Iterable[Path], within: float) -> Iterator[None]:
    """Nobody else writes or ends a hold in these folders meanwhile. OSError or RuntimeError where that cannot be had."""
    until = time.monotonic() + within
    with contextlib.ExitStack() as locks:
        for folder in sorted(set(folders)):
            while True:
                try:
                    locks.enter_context(file_lock(folder / LOCK, blocking=False))
                    break
                except RuntimeError:
                    if time.monotonic() >= until:
                        raise
                    time.sleep(0.05)
        yield


@contextlib.contextmanager
def _looking(state: Path, cache: Path, within: float) -> Iterator[Snapshot]:
    """What is on hold, and as long as this lasts it stays so: nothing is added to a file that was read, and none of them goes."""
    for _ in range(5):
        folders = {path.parent for path in _look(state, cache).files}
        with _locked(folders, within):
            found = _look(state, cache)
            if {path.parent for path in found.files} <= folders:
                yield found
                return
    raise RuntimeError("what is on hold keeps changing")


def look(state: Path, cache: Path) -> Snapshot:
    """What is on hold now. Where the lock cannot be had it is still one reading of each file, which are only ever replaced whole."""
    if present(state, cache):
        with contextlib.suppress(OSError, RuntimeError), _looking(state, cache, LOCK_SECONDS / 5) as found:
            return found
    return _look(state, cache)


def entry(state: Path, cache: Path, job_id: str, claim_id: str, problem: str, pids: Sequence[int]) -> Dict[str, Any]:
    """The record of what may still run. Making it touches no disk, so it is there whatever fails afterwards."""
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job_id": job_id, "claim_id": claim_id, "state": os.path.realpath(str(state)),
            "cache": os.path.realpath(str(cache)), "problem": problem, "may_still_run": list(pids)}


def keep(new: Mapping[str, Any]) -> bool:
    """Write this record down. False if no file took it: then whoever has it must go on holding, and try again.

    A file is written only under its lock. Without it a person could be ending what is in the file, and this record would go with that unseen."""
    written = False
    for path in _files(Path(new["state"]), Path(new["cache"])):
        with contextlib.suppress(OSError, RuntimeError):
            path.parent.mkdir(parents=True, exist_ok=True)
            with _locked([path.parent], LOCK_SECONDS):
                there, raw = _read(path)
                found, whole = _parsed(raw)
                if there and not whole:  # what it said is lost when the file is written again. That it said something is not
                    found.append({"problem": "an earlier record could not be read", "may_still_run": [], "was": "not read" if raw is None else hashlib.sha256(raw).hexdigest()})
                write_json_atomic(str(path), {"holds": [*(one for one in found if one != new), dict(new)]}, durable=True)
                written = True
    return written


def write(state: Path, cache: Path, job_id: str, claim_id: str, problem: str, pids: Sequence[int]) -> bool:
    """Hold this machine's workers. False if the hold could not be written anywhere."""
    return keep(entry(state, cache, job_id, claim_id, problem, pids))


def unwritten_in_words(new: Mapping[str, Any]) -> str:
    """The same for a record that no file has taken yet. There is nothing to end before one has."""
    return "%s. The hold could not be written down: there is no room on the disk, or the hold's lock cannot be had. Runner tries again, and starts no job from the Hub meanwhile" % what_may_run([new])


def what_may_run(found: Sequence[Mapping[str, Any]]) -> str:
    pids = sorted({pid for one in found for pid in one.get("may_still_run") or [] if type(pid) is int})
    jobs = sorted({str(one["job_id"]) for one in found if one.get("job_id")})
    from_job = " from %s" % ", ".join(jobs) if jobs else ""
    check = "Check and end PID %s first" % ", ".join(map(str, pids)) if pids else "Check first that nothing of it still runs"
    return "this machine is on hold: a program that the model wrote%s may still be running, so no job from the Hub is started here, also after a restart. %s" % (from_job, check)


def cleared(folder: Path, record: Path) -> bool:
    """Whether a person ended the hold with this very run record in the job's folder."""
    try:
        return json.loads((folder / CLEARED).read_text(encoding="utf-8"))["record_sha256"] == _digest(record) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clear(state: Path, cache: Path, shown: str) -> List[Mapping[str, Any]]:
    """End the hold that a person was shown, for every worker that it held. Returns what it was for, or nothing where there is no hold.

    `shown` is the name of what they had in front of them. Where anything came or went since, nothing ends and Changed is raised. It is compared,
    and ended, under the locks that a hold is written under.

    Each job is made ready to continue first, for the case that the Hub never heard that it failed or its owner puts it back:
    its saved failure goes, and its folder says that a person has looked. The files of the hold go last.
    """
    if not present(state, cache):
        return []
    with _looking(state, cache, LOCK_SECONDS) as now:
        if now.held and shown != now.name:
            raise Changed(now)
        _end(now)
        return list(now.records)


def _end(now: Snapshot) -> None:
    for folder, run in zip(map(_job_folder, now.records), now.runs):
        with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
            if folder and folder.is_dir():
                write_json_atomic(str(folder / CLEARED), {"record_sha256": run}, durable=True)  # the run record that was compared, not one of a later moment
                failed = folder / "failed.json"
                if failed.is_file() and json.loads(failed.read_text(encoding="utf-8")).get("reason") == REASON:
                    failed.unlink()
    for path in now.files:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
