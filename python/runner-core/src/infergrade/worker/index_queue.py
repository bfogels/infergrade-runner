"""Capability index jobs for the ordinary listener, `infergrade start`, which takes them unless it is started with --no-capability-index.

The jobs wait in the Hub's experimental queue, and `experimental_jobs.work_once` takes and finishes them here as it does for the
separate worker, with the same folder, lock, recovery and rules. What this adds is what the listener needs beside it: when to
look, what to do where the queue refuses this machine, the pause that the owner sets, and one hold for jobs of both kinds.
"""

import contextlib
import os
import stat
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional

from infergrade import capability_index_job as index_job
from infergrade import experimental_jobs, transport
from infergrade import public_harness as lane
from infergrade.admission import claim_admission
from infergrade.kept_folder import can_be_made

from .hold import Hold
from .status import RunnerStatus

IDLE_SECONDS = 15.0  # between two looks at a queue with nothing for this machine, as the separate worker's
WAIT_SECONDS = 60.0  # after a job that could not start now
RARELY_SECONDS = 1800.0  # after an answer that will not change by itself: a refusal, or something that this machine lacks
PRESENCE_SECONDS = 30.0
WORKING = "Running a capability index job."
NONE_TAKEN = "no capability index jobs are taken: "
TAKEN_AGAIN = "capability index jobs are taken again"
TAKEN = "the Hub gives capability index jobs to this machine"  # said at its first answer, and not before
FOLDER_AWAY = NONE_TAKEN + "the folder for models is not there, or its drive is not connected: %s"
NOTICE = ("Runner does not delete the models that it downloads for index jobs. Programs that a model writes are run to test them, in Runner's sandbox and nowhere else. "
          "To take ordinary jobs only, start with --no-capability-index.")


def default_files() -> Path:
    """The folder for the models and servers of index jobs, beside Runner's other caches. Not the one of ordinary jobs' models, `artifacts`: that is
    kept by a record of its own, which a size limit and a clearing go by, and an index run puts its files down by their plain names."""
    return Path.home() / ".cache" / "infergrade" / "capability-index"


class _Held(Exception):
    """An index job is not begun and not continued now. Nothing was taken from the queue."""


class _Queue(experimental_jobs.Queue):
    """The same queue, asked for a job only while the owner has not paused this machine."""

    def __init__(self, jobs: "IndexJobs", api_url: str, api_token: Optional[str]) -> None:
        super().__init__(api_url, api_token)
        self.jobs = jobs

    def claim(self, claim_id: str, offer: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        with claim_admission() as allowed:  # until the Hub has answered, as for an ordinary claim: a pause that returns is one that holds
            finish_only = self.jobs.finish_only or not allowed
            if finish_only:
                if not self.jobs.had_claim:
                    raise _Held
                index = dict(offer.get("capability_index") or {})  # the Hub continues an earlier claim, and has nothing new for a machine that is not ready
                if "options" in index:
                    index["options"] = {**index["options"], "ready": False}
                offer = {**offer, "ready": [], **({"capability_index": index} if index else {})}
            job = super().claim(claim_id, offer)
        if not finish_only:  # to a machine that is not ready the Hub says nothing of what it would give
            self.jobs.answered()
        if job is None:
            return None
        folder = self.jobs.state / str(job.get("job_id"))
        if finish_only and not any((folder / name).is_file() for name in ("result.json", "failed.json")):
            raise _Held  # it goes on later. How a job ended is told also now
        self.jobs.working.set()
        return job


class IndexJobs:
    """One look at a time at the experimental queue. No answer of it, and no fault on this side, ends the listener."""

    def __init__(self, api_url: str, api_token: Optional[str], state: Path, files: Path, say: Callable[[str], None], own_files: bool = False) -> None:
        """`own_files`: the folder for models is Runner's own, which is made where it is missing. One that a person chose never is."""
        self.state, self.api_url, self.say = state, api_url, say
        self.seldom = experimental_jobs.Seldom(say)
        self.machine = index_job.Machine(files, True, own_files=own_files)
        self.disk: Optional[int] = None  # the one that the folder for models was on when it was first used
        self.queue = _Queue(self, api_url, api_token)
        self.hold = Hold(state, say, self.queue)
        self.working = threading.Event()  # a job was taken and is not finished
        self.finish_only = self.had_claim = self.announced = self.given = False
        self.next_look = self.checked_until = 0.0
        self.said: Optional[str] = None  # why there are no index jobs, as it was last said

    def has_claim(self) -> bool:
        """Whether a job is not settled yet: Runner was killed during it, or the Hub has not confirmed how it ended."""
        return (self.state / "claim.json").is_file()

    def begin(self) -> None:
        """At the start and before any job: what an index job does here and who sees its result, or why there are none."""
        with contextlib.suppress(RuntimeError, OSError, ValueError, KeyError, TypeError):  # the first turn meets it again and says it
            self._can_run()

    def turn(self, runner: RunnerStatus) -> Dict[str, Any]:
        """Take and finish at most one job. {"claimed": whether one ended here, "completed": whether with a result, "stop": whether a person asked to stop}."""
        self.had_claim, held = self.has_claim(), self.hold.on()
        if held and (self.queue.left is not None or not self.had_claim) or time.monotonic() < self.next_look:
            return {}
        try:
            if held:  # the Hub may not have heard yet how that job ended. Nothing else is done, and what this machine can run does not matter
                self.finish_only = True
            else:
                can_run = self._can_run()
                away = can_run and self._folder_is_away()
                self.finish_only = away or not can_run
                if self.finish_only and not self.had_claim:
                    return self._wait(WAIT_SECONDS if away else RARELY_SECONDS)
            with self._presence(runner):
                outcome = experimental_jobs.work_once(self.queue, {}, self.state, lane.default_cache(), self.say, None, self.machine)
        except _Held:
            self._drop_unsent_claim()
            return self._wait(WAIT_SECONDS)
        except experimental_jobs.OnHold:
            return self._wait(WAIT_SECONDS)
        except (experimental_jobs.Refused, transport.RunnerTokenInvalidError) as error:
            self._drop_unsent_claim()
            return self._no_access(getattr(error, "status", 401))
        except experimental_jobs.Unreachable as error:
            self.seldom("capability index jobs: %s; trying again" % error)
            return self._wait(IDLE_SECONDS)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
            self.seldom("capability index jobs: %s" % error)
            return self._wait(WAIT_SECONDS)
        return self._after(outcome)

    def _after(self, outcome: Mapping[str, Any]) -> Dict[str, Any]:
        status, reason = outcome.get("status"), outcome.get("reason")
        if reason == experimental_jobs.ACCESS_REFUSED:
            self._no_access(403)
        else:
            if reason == index_job.index_run().FOLDER_GONE:  # known now, and not only at the next look
                self._say_once(FOLDER_AWAY % self.machine.files)
            self._wait(0.0 if status == "completed" else WAIT_SECONDS if status in ("busy", "released") else IDLE_SECONDS)
        if status == "busy":
            self.seldom("capability index jobs wait: %s" % reason)
        return {"claimed": status in ("completed", "failed"), "completed": status == "completed", "stop": bool(outcome.get("asked_to_stop"))}

    def _folder_is_away(self) -> bool:
        """Whether the folder for models is gone, as with a drive that was taken out. A folder of its name on another disk is not it: a model
        written there would fill the wrong one. Runner's own folder is made by the first job that needs it, so here it may still be missing."""
        files = self.machine.files
        with contextlib.suppress(OSError):
            if self.disk is None:
                if self.machine.own_files and can_be_made(files):
                    return False
                self.disk = os.lstat(files).st_dev
            now = os.lstat(files)  # a link that was put in its place is not the folder
            if stat.S_ISDIR(now.st_mode) and now.st_dev == self.disk:
                return False
        self._say_once(FOLDER_AWAY % files)
        return True

    def _can_run(self) -> bool:
        """Whether this machine can run the index. The offer names it only then, and what is missing is said once."""
        if time.monotonic() < self.checked_until:
            return True
        problem = index_job.offer_problem({}, self.machine)
        if problem is None:
            index = index_job.index_run()
            harnesses = {index.COMPONENTS[name]["harness"] for panels in index.TIERS.values() for name in panels}
            problem = index.harness_python_problem(harnesses, None, lane.default_cache())
        if problem:
            self._say_once(NONE_TAKEN + problem.split(". Any ")[0])  # what follows is for the command that takes --python
            return False
        self.checked_until = time.monotonic() + RARELY_SECONDS
        if not self.announced:
            self.announced = self.queue.said_public = True
            for line in experimental_jobs.beginning(self.api_url, self.machine, [index_job.JOB_TYPE], {}, self.state)[1:]:
                self.say(line)
            self.say(NOTICE)
        return True

    def _no_access(self, status: int) -> Dict[str, Any]:
        why = "this Hub does not have them" if status == 404 else "the Hub does not give them to this account or machine" if status in (401, 403) else "the Hub refused to be asked for them"
        self._say_once(NONE_TAKEN + "%s (HTTP %d). Ordinary jobs go on" % (why, status))
        return self._wait(RARELY_SECONDS)

    def _say_once(self, line: str) -> None:
        if line != self.said:
            self.said = line
            self.say(line)

    def answered(self) -> None:
        """The queue has answered a machine that is ready for a job: this account and machine get them."""
        if self.said is not None:
            self.say(TAKEN_AGAIN)
        elif not self.given:
            self.say(TAKEN)
        self.said, self.given = None, True

    def _wait(self, seconds: float) -> Dict[str, Any]:
        self.next_look = time.monotonic() + seconds
        return {}

    def _drop_unsent_claim(self) -> None:
        """`work_once` writes a claim down before it asks. The Hub gave nothing for this one, so it is not an earlier claim the next time."""
        if not self.had_claim:
            with contextlib.suppress(OSError):
                (self.state / "claim.json").unlink()

    @contextlib.contextmanager
    def _presence(self, runner: RunnerStatus) -> Iterator[None]:
        """An index job can take hours. Meanwhile the Hub hears that this machine is there and busy, as it does during an ordinary job."""
        done = threading.Event()

        def tell() -> None:
            while not done.is_set():
                if self.working.wait(0.2) and not done.is_set():
                    with contextlib.suppress(Exception):  # a job never fails for this
                        transport.heartbeat_runner(runner.api_url, status="busy", **runner.fields(WORKING))
                    done.wait(PRESENCE_SECONDS)

        self.working.clear()
        thread = threading.Thread(target=tell, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            self.working.set()
            thread.join()
            self.working.clear()
