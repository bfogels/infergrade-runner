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
from pathlib import Path
import shlex
import time
from typing import Any, Dict, List, Optional, Sequence

from .atomic_json import write_json_atomic

NAME = "cleanup-hold.json"
CLEARED = "cleanup-cleared.json"  # in a job's folder: the digest of the run record that the person had in front of them
REASON = "a program that the model wrote may still be running on this machine, and its worker takes no job until a person has checked there"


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


def entries(state: Path, cache: Path) -> List[Dict[str, Any]]:
    """What left something behind, each once. Empty also where a hold cannot be read, so ask `present` whether there is one."""
    found: List[Dict[str, Any]] = []
    for path in _files(state, cache):
        found += [one for one in _entries(path) if one not in found]
    return found


def write(state: Path, cache: Path, job_id: str, claim_id: str, problem: str, pids: Sequence[int]) -> bool:
    """Hold this machine's workers. False if the hold could not be written anywhere."""
    new = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job_id": job_id, "claim_id": claim_id, "state": str(state.resolve()),
           "cache": str(cache.resolve()), "problem": problem, "may_still_run": list(pids)}
    written = False
    for path in _files(state, cache):
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json_atomic(str(path), {"holds": [*_entries(path), new]}, durable=True)
            written = True
    return written


def in_words(state: Path, cache: Path) -> str:
    """Why nothing is started, and exactly what to do. For this machine's own output only: it names PIDs and folders."""
    found = entries(state, cache)
    pids = sorted({pid for one in found for pid in one.get("may_still_run") or [] if type(pid) is int})
    jobs = sorted({str(one.get("job_id")) for one in found})
    from_job = " from %s" % ", ".join(jobs) if jobs else ""
    look = "Check and end PID %s first" % ", ".join(map(str, pids)) if pids else "Check first that nothing of it still runs"
    return ("this machine is on hold: a program that the model wrote%s may still be running, so the experimental worker starts nothing, also after a restart. "
            "%s. Then end the hold with: infergrade experimental-worker --clear-hold --state %s" % (from_job, look, shlex.quote(str(state.resolve()))))


def cleared(folder: Path, record: Path) -> bool:
    """Whether a person ended the hold with this very run record in the job's folder."""
    try:
        return json.loads((folder / CLEARED).read_text(encoding="utf-8"))["record_sha256"] == _digest(record) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clear(state: Path, cache: Path) -> List[Dict[str, Any]]:
    """End the hold, for every worker that it held. Returns what it was for.

    Each job is made ready to continue first, for the case that the Hub never heard that it failed or its owner puts it back:
    its saved failure goes, and its folder says that a person has looked. The files of the hold go last.
    """
    found, files = entries(state, cache), _files(state, cache)
    for one in found:
        with contextlib.suppress(KeyError, TypeError, ValueError, OSError):
            folder = Path(one["state"]) / one["job_id"]
            files += _files(Path(one["state"]), Path(one["cache"]))
            if folder.is_dir():
                write_json_atomic(str(folder / CLEARED), {"record_sha256": _digest(folder / "index" / "index-run.json")}, durable=True)
                failed = folder / "failed.json"
                if failed.is_file() and json.loads(failed.read_text(encoding="utf-8")).get("reason") == REASON:
                    failed.unlink()
    for path in dict.fromkeys(files):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
    return found
