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
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence

from .atomic_json import write_json_atomic
from .process_locks import file_lock

NAME = "cleanup-hold.json"
LOCK = "cleanup-hold.lock"  # beside it. Held while a hold is written, and while one is compared and ended
CLEARED = "cleanup-cleared.json"  # in a job's folder: the digest of the run record that the person had in front of them
REASON = "a program that the model wrote may still be running on this machine, and its worker takes no job until a person has checked there"


class Changed(RuntimeError):
    """What is on hold is no longer what the person was shown."""


def _digest(record: Path) -> Optional[str]:
    try:
        return hashlib.sha256(record.read_bytes()).hexdigest()
    except OSError:
        return None


def _entries(path: Path) -> List[Dict[str, Any]]:
    try:
        return [one for one in json.loads(path.read_text(encoding="utf-8"))["holds"] if isinstance(one, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _files(state: Path, cache: Path) -> List[Path]:
    return list(dict.fromkeys(folder.resolve() / NAME for folder in (state, cache)))


def present(state: Path, cache: Path) -> bool:
    return any(path.exists() or path.is_symlink() for path in _files(state, cache))


def _all_files(state: Path, cache: Path) -> List[Path]:
    """The files of this hold, with those that its records name: a job of another state folder is held in that folder too."""
    files = _files(state, cache)
    for path in files:  # it grows while it is read
        for one in _entries(path):
            with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
                files += [more for more in _files(Path(one["state"]), Path(one["cache"])) if more not in files]
    return files


def entries(state: Path, cache: Path) -> List[Dict[str, Any]]:
    """What left something behind, each once. Empty also where a hold cannot be read, so ask `present` whether there is one."""
    found: List[Dict[str, Any]] = []
    for path in _all_files(state, cache):
        found += [one for one in _entries(path) if one not in found]
    return found


def shown_as(state: Path, cache: Path) -> str:
    """A short name for exactly the records that are on hold now. Another record gives another name, also one with the same PIDs."""
    parts = set()
    for path in _all_files(state, cache):
        found = _entries(path)
        parts |= {json.dumps(one, sort_keys=True) for one in found}
        if not found and (path.exists() or path.is_symlink()):
            parts.add("%s cannot be read: %s" % (path, _digest(path)))
    return hashlib.sha256("\n".join(sorted(parts)).encode("utf-8")).hexdigest()[:16]


@contextlib.contextmanager
def _alone(state: Path, cache: Path) -> Iterator[None]:
    """Nobody else writes or ends a hold of these two folders meanwhile."""
    with contextlib.ExitStack() as locks:
        for folder in sorted({state.resolve(), cache.resolve()}):
            folder.mkdir(parents=True, exist_ok=True)
            locks.enter_context(file_lock(folder / LOCK))
        yield


def entry(state: Path, cache: Path, job_id: str, claim_id: str, problem: str, pids: Sequence[int]) -> Dict[str, Any]:
    """The record of what may still run. Making it touches no disk, so it is there whatever fails afterwards."""
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job_id": job_id, "claim_id": claim_id, "state": os.path.realpath(str(state)),
            "cache": os.path.realpath(str(cache)), "problem": problem, "may_still_run": list(pids)}


def keep(new: Mapping[str, Any]) -> bool:
    """Write this record down. False if it could not be written anywhere: then whoever has it must go on holding, and try again."""
    state, cache, written = Path(new["state"]), Path(new["cache"]), False
    with contextlib.ExitStack() as locks:
        with contextlib.suppress(OSError, RuntimeError):  # a hold is never left out for want of a lock
            locks.enter_context(_alone(state, cache))
        for path in _files(state, cache):
            with contextlib.suppress(OSError):
                path.parent.mkdir(parents=True, exist_ok=True)
                write_json_atomic(str(path), {"holds": [*(one for one in _entries(path) if one != new), dict(new)]}, durable=True)
                written = True
    return written


def write(state: Path, cache: Path, job_id: str, claim_id: str, problem: str, pids: Sequence[int]) -> bool:
    """Hold this machine's workers. False if the hold could not be written anywhere."""
    return keep(entry(state, cache, job_id, claim_id, problem, pids))


def in_words(state: Path, cache: Path) -> str:
    """Why nothing is started, and exactly what to do. For this machine's own output only: it names PIDs and folders."""
    return "%s. Then end the hold with: infergrade experimental-worker --clear-hold %s --state %s" % (
        _what(entries(state, cache)), shown_as(state, cache), shlex.quote(str(state.resolve())))


def unwritten_in_words(new: Mapping[str, Any]) -> str:
    """The same for a record that no disk has taken yet. There is nothing to end before one has."""
    return "%s. The hold could not be written to the disk. Free some room there: Runner tries again, and starts nothing meanwhile" % _what([new])


def _what(found: Sequence[Mapping[str, Any]]) -> str:
    pids = sorted({pid for one in found for pid in one.get("may_still_run") or [] if type(pid) is int})
    jobs = sorted({str(one.get("job_id")) for one in found})
    from_job = " from %s" % ", ".join(jobs) if jobs else ""
    look = "Check and end PID %s first" % ", ".join(map(str, pids)) if pids else "Check first that nothing of it still runs"
    return "this machine is on hold: a program that the model wrote%s may still be running, so the experimental worker starts nothing, also after a restart. %s" % (from_job, look)


def cleared(folder: Path, record: Path) -> bool:
    """Whether a person ended the hold with this very run record in the job's folder."""
    try:
        return json.loads((folder / CLEARED).read_text(encoding="utf-8"))["record_sha256"] == _digest(record) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clear(state: Path, cache: Path, shown: Optional[str] = None) -> List[Dict[str, Any]]:
    """End the hold, for every worker that it held. Returns what it was for.

    With `shown`, the name of the records that a person had in front of them (`shown_as`), only exactly those end: where a record came or
    went since, nothing does, and Changed is raised. It is compared under the lock that a hold is written under.

    Each job is made ready to continue first, for the case that the Hub never heard that it failed or its owner puts it back:
    its saved failure goes, and its folder says that a person has looked. The files of the hold go last.
    """
    if not present(state, cache):
        return []
    with _alone(state, cache):
        if shown is not None and shown != shown_as(state, cache):
            raise Changed("what is on hold has changed since it was shown, so nothing was ended")
        return _clear(state, cache)


def _clear(state: Path, cache: Path) -> List[Dict[str, Any]]:
    found, files = entries(state, cache), _all_files(state, cache)
    for one in found:
        with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
            folder = Path(one["state"]) / one["job_id"]
            if folder.is_dir():
                write_json_atomic(str(folder / CLEARED), {"record_sha256": _digest(folder / "index" / "index-run.json")}, durable=True)
                failed = folder / "failed.json"
                if failed.is_file() and json.loads(failed.read_text(encoding="utf-8")).get("reason") == REASON:
                    failed.unlink()
    for path in files:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
    return found
