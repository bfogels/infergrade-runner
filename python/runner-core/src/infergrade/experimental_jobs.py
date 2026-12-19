"""Experimental: run typed benchmark jobs that a Hub queues for this machine.

Off unless the owner starts it with a setup file. The Hub sends only a job type, the name
of a setup and numbers. Which model file, server program or address a setup name means is
decided here, in a file that never leaves this machine.

A job runs at most once. Its result is saved before it is reported, so after a crash or a
lost connection the saved result is sent again and nothing is run twice.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from . import endpoint_performance as perf, public_harness as lane, transport
from .atomic_json import write_json_atomic
from .process_locks import file_lock

JOB_VERSION = 1
TYPES = ("endpoint-performance", "public-benchmark")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_WHOLE = {"output_tokens_per_item": 65536, "total_output_tokens": 50_000_000, "wall_seconds": 604800, "request_timeout_seconds": 7200,
          "requests_per_level": 1000, "max_tokens": 65536, "first_answer_target_ms": 600_000}
HEARTBEAT_SECONDS = 15.0


class ClaimEnded(RuntimeError):
    """The Hub took the job back, for example because its owner cancelled it."""


class JobError(RuntimeError):
    """A job or setup file was refused. The message is safe to send to the Hub."""


# What a Hub may ask for -------------------------------------------------------------------------

def _closed(value: Any, where: str, required: Mapping[str, type], optional: Mapping[str, type] = {}) -> Dict[str, Any]:
    allowed = {**required, **optional}
    if not isinstance(value, dict) or set(value) - set(allowed) or set(required) - set(value):
        raise JobError("%s does not have exactly the allowed fields" % where)
    for name, item in value.items():
        if type(item) is not allowed[name]:
            raise JobError("%s.%s has the wrong kind of value" % (where, name))
        if type(item) is int and name in _WHOLE and not 1 <= item <= _WHOLE[name]:
            raise JobError("%s.%s is out of range" % (where, name))
        if type(item) is str and not _NAME.fullmatch(item):
            raise JobError("%s.%s is not a plain name" % (where, name))
    return value


def validate_job(job: Any) -> Dict[str, Any]:
    """The whole vocabulary. No path, address, command or free text fits in it."""
    common = {"job_version": int, "type": str, "setup": str, "limits": dict}
    if not isinstance(job, dict) or job.get("type") not in TYPES or type(job.get("job_version")) is not int or job["job_version"] != JOB_VERSION:
        raise JobError("this Runner does not support that kind of job")
    if job["type"] == "public-benchmark":
        _closed(job, "job", {**common, "panel": str, "protocol": str})
        _closed(job["limits"], "limits", dict.fromkeys(("output_tokens_per_item", "total_output_tokens", "wall_seconds", "request_timeout_seconds"), int))
        if job["protocol"] != "paired_v1":
            raise JobError("only the paired_v1 protocol can be queued")  # reference_v1 needs a sampler quoted from a model card
        return job
    _closed(job, "job", {**common, "workload": str, "load": dict, "reply": dict}, {"first_answer_target_ms": int})
    _closed(job["limits"], "limits", {"wall_seconds": int, "request_timeout_seconds": int})
    _closed(job["reply"], "reply", {"max_tokens": int, "thinking": bool})
    levels = _closed(job["load"], "load", {"concurrency": list, "requests_per_level": int})["concurrency"]
    if not 1 <= len(levels) <= 8 or any(type(level) is not int or not 1 <= level <= 64 for level in levels):
        raise JobError("load.concurrency must be 1 to 8 whole numbers between 1 and 64")
    return job


# What this machine offers -----------------------------------------------------------------------

def load_setups(path: Path) -> Dict[str, Dict[str, Any]]:
    """{"setups": {"<name>": {"model": {...}, "server": {...}}}}, as in the benchmark lane's request."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        setups = document["setups"]
        if set(document) != {"setups"} or not setups or not all(_NAME.fullmatch(name) and set(setup) == {"model", "server"} for name, setup in setups.items()):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise JobError("the setup file is missing or has an unexpected shape") from None
    for setup in setups.values():
        lane.validate_request({"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1", **setup,
                               "limits": {"output_tokens_per_item": 1, "total_output_tokens": 1, "wall_seconds": 10, "request_timeout_seconds": 5}})
    return setups


def build_request(job: Mapping[str, Any], setups: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The standalone lane's own request, with this machine's setup filled in."""
    if job["setup"] not in setups:
        raise JobError("this Runner has no setup with that name")
    version = lane.REQUEST_VERSION if job["type"] == "public-benchmark" else perf.REQUEST_VERSION
    return {"request_version": version, **setups[job["setup"]], **{key: value for key, value in job.items() if key not in ("job_version", "type", "setup")}}


# One job ----------------------------------------------------------------------------------------

class Stop:
    """Why a running job has to end early: "interrupted" here, or "lost" because the Hub took it back."""

    def __init__(self) -> None:
        self.reason: Optional[str] = None

    def request(self, reason: str) -> None:
        self.reason = self.reason or reason


def run_job(job: Mapping[str, Any], folder: Path, setups: Mapping[str, Mapping[str, Any]], cache: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """The finished report. Uses a saved one if there is one, and continues a panel where it stopped."""
    saved = folder / "result.json"
    if saved.is_file():
        say("already finished here; sending the saved result")
        return lane._load(saved)
    request = build_request(job, setups)
    if job["type"] == "public-benchmark":
        output = folder / "run"
        state = lane._load(output / "run.json")["state"] if (output / "run.json").is_file() else None
        report = lane._load(output / "report.json") if state == "complete" else lane.run(request, output, cache, resume=state is not None, say=say)
        stopped = report["attempts"][-1]["outcome"] if report["state"] != "complete" else None
    else:  # a timed run cannot be continued, so each attempt gets a new folder
        done = [path for path in sorted(folder.glob("run-*/report.json")) if lane._load(path)["state"] == "complete"]
        report = lane._load(done[0]) if done else perf.run(request, folder / ("run-%d" % (len(list(folder.glob("run-*"))) + 1)), cache, say)
        stopped = report["stopped_by"]
    if stopped == "interrupted":
        raise InterruptedError
    write_json_atomic(str(saved), report)
    return report


def reason_text(error: BaseException) -> str:
    """Fixed wording only. Text from another program, which can hold paths or replies, stays here."""
    if isinstance(error, lane.HarnessError):
        return str(error) if str(error).startswith("not started: ") else str(error).split(": ")[0]
    return str(error) if isinstance(error, JobError) else "unexpected %s" % type(error).__name__


class Queue:
    """This machine's side of the Hub's experimental queue."""

    def __init__(self, api_url: str, api_token: Optional[str] = None) -> None:
        self.api_url, self.api_token = api_url, api_token

    def call(self, path: str, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        status, body = transport._json_request(self.api_url, "/v1/experimental-jobs" + path, method="POST", payload=dict(payload), api_token=self.api_token, timeout=30)
        return status, body if isinstance(body, dict) else {}

    def claim(self, claim_id: str, offer: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The same claim_id gets the same job again, so a lost answer loses nothing."""
        status, body = self.call("/claim", {"claim_id": claim_id, **offer})
        if status >= 400:
            raise JobError("the Hub refused the claim (HTTP %d)" % status)
        return body.get("job")

    def complete(self, job_id: str, claim_id: str, report: Mapping[str, Any], tries: int = 5, wait: float = 2.0) -> bool:
        """True only when the Hub confirms this job, this claim and exactly this report."""
        digest = lane._digest(report)
        for attempt in range(tries):
            with contextlib.suppress(OSError, ValueError):
                status, body = self.call("/%s/complete" % job_id, {"claim_id": claim_id, "report_sha256": digest, "report": report})
                if status == 200 and (body.get("job_id"), body.get("status"), body.get("report_sha256")) == (job_id, "completed", digest):
                    return True
                if status in (404, 409, 410):
                    raise ClaimEnded
                if 400 <= status < 500:
                    raise JobError("the Hub did not accept the result (HTTP %d)" % status)
            time.sleep(wait * (attempt + 1))
        return False


@contextlib.contextmanager
def _kept_alive(queue: Queue, job_id: str, claim_id: str, stop: Stop):
    """Renew the lease. If the Hub says the claim is over, stop the run."""
    done = threading.Event()

    def beat() -> None:
        last = time.monotonic()
        while not done.wait(min(1.0, HEARTBEAT_SECONDS)):
            if stop.reason:  # repeated, because a run that is still starting does not listen yet
                os.kill(os.getpid(), signal.SIGTERM)  # the lanes turn this into an orderly stop
            elif time.monotonic() - last >= HEARTBEAT_SECONDS:
                last = time.monotonic()
                with contextlib.suppress(OSError, ValueError):
                    if queue.call("/%s/heartbeat" % job_id, {"claim_id": claim_id})[0] in (404, 409, 410):
                        stop.request("lost")

    def interrupted(*_args: Any) -> None:
        stop.request("interrupted")

    before = {number: signal.signal(number, interrupted) for number in (signal.SIGINT, signal.SIGTERM)}
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        for number, handler in before.items():
            signal.signal(number, handler)


def work_once(queue: Queue, setups: Mapping[str, Mapping[str, Any]], state: Path, cache: Path, say: Callable[[str], None]) -> Dict[str, Any]:
    """Claim and finish at most one job. Returns what happened to it."""
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    with file_lock(state / "worker.lock", blocking=False, busy_message="another experimental worker uses this folder"):
        pending = state / "claim.json"
        claim_id = lane._load(pending)["claim_id"] if pending.is_file() else uuid.uuid4().hex
        write_json_atomic(str(pending), {"claim_id": claim_id})  # kept until this claim is settled
        claimed = queue.claim(claim_id, {"types": list(TYPES), "setups": sorted(setups)})
        if claimed is None:
            return {"claimed": False}
        job_id, outcome = claimed["job_id"], {"claimed": True, "job_id": claimed["job_id"]}
        if not re.fullmatch(r"[a-z0-9-]{8,64}", str(job_id)):
            raise JobError("the Hub sent an unexpected job id")
        stop, folder = Stop(), state / job_id
        say("job %s" % job_id)
        try:
            job = validate_job(claimed["job"])
            folder.mkdir(exist_ok=True, mode=0o700)
            spec = folder / "job.json"
            if spec.is_file() and lane._load(spec) != job:
                raise JobError("the Hub changed a job this Runner already started")
            write_json_atomic(str(spec), job)
            with _kept_alive(queue, job_id, claim_id, stop):
                report = run_job(job, folder, setups, cache, say)
            if stop.reason == "lost":
                raise InterruptedError
            if not queue.complete(job_id, claim_id, report):
                say("the Hub did not confirm the result; it is saved and will be sent again")
                return {**outcome, "status": "unconfirmed"}
            outcome["status"] = "completed"
        except (InterruptedError, ClaimEnded) as ended:
            lost = stop.reason == "lost" or isinstance(ended, ClaimEnded)
            outcome["status"] = "lost" if lost else "interrupted"
            if not lost:
                with contextlib.suppress(OSError, ValueError):
                    queue.call("/%s/release" % job_id, {"claim_id": claim_id, "reason": "interrupted"})
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
            reason = reason_text(error)
            outcome.update(status="released" if reason.startswith("not started: ") else "failed", reason=reason)
            say(str(error))
            with contextlib.suppress(OSError, ValueError):
                queue.call("/%s/%s" % (job_id, "release" if outcome["status"] == "released" else "fail"), {"claim_id": claim_id, "reason": reason[:300]})
        pending.unlink()
        return outcome


# Command line -----------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--setups", required=True, help="JSON file that says which model and server each setup name means. It stays on this machine.")
    parser.add_argument("--state", help="Folder for jobs and results. Default: ~/.infergrade/experimental-jobs")
    parser.add_argument("--api-url", help="Defaults to the paired Hub.")
    parser.add_argument("--once", action="store_true", help="Run at most one job, then stop.")
    parser.add_argument("--poll-seconds", type=float, default=15.0)


def command(args: argparse.Namespace, api_url: str) -> int:
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    state = Path(args.state).expanduser() if args.state else Path.home() / ".infergrade" / "experimental-jobs"
    try:
        setups, queue = load_setups(Path(args.setups)), Queue(api_url)
        while True:
            try:
                outcome = work_once(queue, setups, state, lane.default_cache(), say)
            except OSError:
                if args.once:
                    raise
                say("the Hub cannot be reached; trying again")
                outcome = {"claimed": False}
            if args.once or outcome.get("status") == "interrupted":
                print(json.dumps(outcome))
                return {"interrupted": 130, "failed": 4, "released": 3, "lost": 3, "unconfirmed": 3}.get(outcome.get("status", ""), 0)
            if outcome.get("status") != "completed":
                time.sleep(max(1.0, args.poll_seconds))
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

