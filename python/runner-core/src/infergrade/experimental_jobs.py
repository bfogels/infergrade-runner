"""Experimental: run typed benchmark jobs that a Hub queues for this machine.

Off unless the owner starts it, with a setup file or with --capability-index. The Hub sends
only a job type, the name of a setup and numbers. Which model file, server program or address
a setup name means is decided here, in a file that never leaves this machine. With
--capability-index a capability index job may name its model instead, by a pinned link.

A job runs at most once. Its result is saved before it is reported, so after a crash or a
lost connection the saved result is sent again and nothing is run twice.
"""
from __future__ import annotations

import argparse
import contextlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import signal
import socket
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import capability_index_job as index_job, cleanup_hold, cuda_device_policy, endpoint_performance as perf, pairing, public_harness as lane, transport
from .atomic_json import write_json_atomic
from .kept_folder import KeptFolder
from .process_locks import file_lock
from .stop_latch import LATCH

JOB_VERSION = 1
TYPES = ("endpoint-performance", "public-benchmark", index_job.JOB_TYPE)
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_WHOLE = {"output_tokens_per_item": 65536, "total_output_tokens": 50_000_000, "wall_seconds": 604800, "request_timeout_seconds": 7200,
          "requests_per_level": 1000, "max_tokens": 65536, "first_answer_target_ms": 600_000, "component_wall_seconds": 604800,
          "batch": 1000, "slots": index_job.MOST_AT_ONCE}
HEARTBEAT_SECONDS = 15.0
ACCESS_REFUSED = "worker access refused"
SAY_AGAIN_SECONDS = 300.0  # an idle worker says the same thing no more often than this
MOST_SETUPS = 64  # the Hub refuses an offer with more names
TOO_MANY = "more than 64 setups could be offered, and the Hub takes no more at once, so none is offered; remove some from the setup file"


class Unreachable(RuntimeError):
    """No usable answer from the Hub. Worth trying again later."""


class ClaimEnded(RuntimeError):
    """The Hub took the job back, for example because its owner cancelled it."""


class JobError(RuntimeError):
    """A job or setup file was refused. The message is safe to send to the Hub."""


class Refused(JobError):
    """The Hub does not let this machine ask for a job: `status` is its answer. A worker of its own ends here."""

    def __init__(self, status: int) -> None:
        super().__init__("the Hub refused the claim (HTTP %d)" % status)
        self.status = status


class OnHold(RuntimeError):
    """A person has to look at this machine first. The message names PIDs and folders and is never sent."""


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
    """The whole vocabulary. No path, address, command or free text fits in it, but for the links to a model card and to a model file on Hugging Face."""
    common = {"job_version": int, "type": str, "setup": str, "limits": dict}
    if not isinstance(job, dict) or job.get("type") not in TYPES or type(job.get("job_version")) is not int or job["job_version"] != JOB_VERSION:
        raise JobError("this Runner does not support that kind of job")
    if job["type"] == "public-benchmark":
        _closed(job, "job", {**common, "panel": str, "protocol": str})
        _closed(job["limits"], "limits", dict.fromkeys(("output_tokens_per_item", "total_output_tokens", "wall_seconds", "request_timeout_seconds"), int))
        if job["protocol"] != "paired_v1":
            raise JobError("only the paired_v1 protocol can be queued")  # reference_v1 and default_v1 need a sampler quoted from a model card
        return job
    if job["type"] == index_job.JOB_TYPE:
        # The one job under reference_v1. It quotes the sampler with its source, a citation that neither side opens.
        # The model is that of a setup or one that the job names: `job_problem` holds it to exactly one of the two.
        _closed(job, "job", {"job_version": int, "type": str, "limits": dict, "index": str, "tier": str, "protocol": str, "sampler": dict},
                {"setup": str, "model": dict, "batch": int, "slots": int, "index_sha256": str, "settings": dict, "reasoning": dict})
        _closed(job["limits"], "limits", {"component_wall_seconds": int})
        problem = index_job.job_problem(job)
        if problem:
            raise JobError(problem)
        return job
    _closed(job, "job", {**common, "workload": str, "load": dict, "reply": dict}, {"first_answer_target_ms": int})
    _closed(job["limits"], "limits", {"wall_seconds": int, "request_timeout_seconds": int})
    _closed(job["reply"], "reply", {"max_tokens": int, "thinking": bool})
    levels = _closed(job["load"], "load", {"concurrency": list, "requests_per_level": int})["concurrency"]
    if not 1 <= len(levels) <= 8 or any(type(level) is not int or not 1 <= level <= 64 for level in levels):
        raise JobError("load.concurrency must be 1 to 8 whole numbers between 1 and 64")
    return job


# What this machine offers -----------------------------------------------------------------------

def check_setup(name: str, setup: Mapping[str, Any]) -> None:
    """Refuse a setup that a job could not use: its model and server as the lane takes them, and what it says about the capability index."""
    lane.validate_request({"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1", "model": setup["model"], "server": setup["server"],
                           "limits": {"output_tokens_per_item": 1, "total_output_tokens": 1, "wall_seconds": 10, "request_timeout_seconds": 5}})
    if index_job.split_model.FIELD in setup["model"]:
        raise JobError("setup %s: a setup names a model in one file" % name)
    problem = index_job.setup_problem(setup)
    if problem:
        raise JobError("setup %s: %s" % (name, problem))


def load_setups(path: Path) -> Dict[str, Dict[str, Any]]:
    """{"setups": {"<name>": {"model": {...}, "server": {...}}}}, as in the benchmark lane's request.

    A setup may hold a third entry, "capability_index", which allows it to run the capability index. See capability_index_job.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        setups = document["setups"]
        if set(document) != {"setups"} or not setups or not all(
                _NAME.fullmatch(name) and {"model", "server"} <= set(setup) <= {"model", "server", index_job.SETUP_KEY} for name, setup in setups.items()):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise JobError("the setup file is missing or has an unexpected shape") from None
    for name, setup in setups.items():
        check_setup(name, setup)
    return setups


def build_request(job: Mapping[str, Any], setups: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The standalone lane's own request, with this machine's setup filled in."""
    if job["setup"] not in setups:
        raise JobError("this Runner has no setup with that name")
    version = lane.REQUEST_VERSION if job["type"] == "public-benchmark" else perf.REQUEST_VERSION
    setup = setups[job["setup"]]
    return {"request_version": version, "model": setup["model"], "server": setup["server"],
            **{key: value for key, value in job.items() if key not in ("job_version", "type", "setup")}}


# One job ----------------------------------------------------------------------------------------

class Stop:
    """An interruption, a lost claim or an explicit refusal of worker access."""

    def __init__(self) -> None:
        self._claim_end: Optional[str] = None
        self.halt = False
        self.asked = False  # by a person or a program that sent this process a signal, whatever else ended the job

    @property
    def reason(self) -> Optional[str]:
        # A heartbeat can return after Ctrl-C. Only the Hub decides whether
        # we can still report or release this claim, even while stopping.
        return self._claim_end or ("interrupted" if self.halt else None)

    def request(self, reason: str) -> None:
        if reason in ("denied", "lost"):
            self._claim_end = reason
        if reason in ("interrupted", "denied"):
            self.halt = True


def _saved_cuda_mask() -> Optional[str]:
    # Even an empty inherited mask is an explicit restriction. Never widen it.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        return None
    try:
        policy = cuda_device_policy.load_policy()
        if policy is None:
            return None
        cards = {card.uuid: card for card in cuda_device_policy.inventory()}
        chosen = policy["devices"]
        for device in chosen:
            card = cards.get(device["uuid"])
            if card is None or card.model != device["model"] or card.memory_mib != device["memory_mib"]:
                raise JobError("Selected GPU hardware changed. Select the cards again before benchmarking.")
        return ",".join(device["uuid"] for device in chosen)
    except JobError:
        raise
    except (ValueError, OSError, RuntimeError):
        raise JobError("Cannot verify the saved GPU selection. Check GPU settings before benchmarking.") from None


def _device_key(mask: Optional[str]) -> str:
    # Local only. Do not combine attempts made with different device visibility.
    return lane._digest([mask, "PCI_BUS_ID"] if mask else
                        [os.environ.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_DEVICE_ORDER")])


@contextlib.contextmanager
def _worker_devices(mask: Optional[str]):
    # The worker is a dedicated single-job process. Both lanes inherit these
    # two settings for llama-server. Restore them before reporting or polling.
    if mask is None:
        yield
        return
    order = os.environ.get("CUDA_DEVICE_ORDER")
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES=mask, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        yield
    finally:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if order is None:
            os.environ.pop("CUDA_DEVICE_ORDER", None)
        else:
            os.environ["CUDA_DEVICE_ORDER"] = order


def run_job(job: Mapping[str, Any], folder: Path, setups: Mapping[str, Mapping[str, Any]], cache: Path, say: Callable[[str], None],
            machine: index_job.Machine = index_job.Machine()) -> Dict[str, Any]:
    """The finished report. Uses a saved one if there is one, and continues a panel or an index run where it stopped."""
    saved = folder / "result.json"
    if saved.is_file():
        say("already finished here; sending the saved result")
        return lane._load(saved)
    if job["type"] == index_job.JOB_TYPE:  # the index run continues by itself in the job's folder, and stops with InterruptedError
        report = index_job.run(job, folder, setups, say, machine)
        write_json_atomic(str(saved), report, durable=True)
        return report
    request = build_request(job, setups)
    earlier = sorted(folder.glob("run-*"), key=lambda path: int(path.name[4:]))
    new = folder / ("run-%d" % (len(earlier) + 1))
    if job["type"] == "public-benchmark":
        # A run killed before it wrote its first record left nothing to continue.
        output = next((path for path in reversed(earlier) if (path / "run.json").is_file()), new)
        state = lane._load(output / "run.json")["state"] if (output / "run.json").is_file() else None
        report = lane._load(output / "report.json") if state == "complete" else lane.run(request, output, cache, resume=state is not None, say=say)
        stopped = report["attempts"][-1]["outcome"] if report["state"] != "complete" else None
    else:  # a timed run cannot be continued, so each attempt gets a new folder
        reports = [lane._load(path / "report.json") for path in earlier if (path / "report.json").is_file()]
        report = next((found for found in reports if found["state"] == "complete"), None) or perf.run(request, new, cache, say)
        stopped = report["stopped_by"]
    if stopped == "interrupted":
        raise InterruptedError
    write_json_atomic(str(saved), report, durable=True)
    return report


def offer_now(setups: Mapping[str, Mapping[str, Any]], usable: Any = None,
              machine: index_job.Machine = index_job.Machine()) -> Tuple[List[str], Mapping[str, Mapping[str, Any]], Optional[str]]:
    """The job types and setups to name to the Hub, and why something is missing. Runner never chooses which setups to leave out.

    The capability index is named only if this copy of Runner carries what its run reads, and a setup allows it or the
    worker was started with --capability-index. The other types need a setup, so a worker without any names the index alone.
    """
    if machine.model_fetch and not setups:
        problem = index_job.offer_problem(setups, machine)
        return ([] if problem else [index_job.JOB_TYPE]), {}, problem
    types, offered, missing = usable.now() if usable else (
        [name for name in TYPES if name != index_job.JOB_TYPE or not index_job.offer_problem(setups, machine)], setups, None)
    return (types, {}, TOO_MANY) if len(offered) > MOST_SETUPS else (types, offered, missing)


def ready_now(setups: Mapping[str, Mapping[str, Any]]) -> Tuple[List[str], Optional[str]]:
    """The setups that could run at this moment, and why the others cannot.

    An attached server is running already, so only managed setups need every other server gone.
    """
    sample, ready, problem = lane.machine_sample(), [], None
    found = {managed: lane.readiness_problem(sample, lane.competing_benchmark(servers=managed))
             for managed in {setup["server"].get("mode") == "managed" for setup in setups.values()}}
    for name, setup in sorted(setups.items()):
        why = found[setup["server"].get("mode") == "managed"]
        problem = problem or why
        if not why:
            ready.append(name)
    return ready, problem


def reason_text(error: BaseException) -> str:
    """Fixed wording only. Text from another program, which can hold paths or replies, stays here."""
    if str(error) == "Another public benchmark run is active.":
        return "not started: another benchmark is running"
    if isinstance(error, lane.HarnessError) and str(error).endswith("try again later"):
        return "not started: the port of the earlier attempt is in use"
    if isinstance(error, lane.HarnessError):
        return str(error) if str(error).startswith("not started: ") else str(error).split(": ")[0]
    return str(error) if isinstance(error, JobError) else "unexpected %s" % type(error).__name__


class Queue:
    """This machine's side of the Hub's experimental queue."""

    def __init__(self, api_url: str, api_token: Optional[str] = None) -> None:
        self.api_url, self.api_token = api_url, api_token
        self.said_public = False  # whether this worker has said that index results are public
        self.left: Optional[Dict[str, Any]] = None  # what a job of this process left running, until that is written down. While it is there nothing may start

    def say_public(self, say: Callable[[str], None]) -> None:
        """Before the first index report that this worker sends, wherever the report comes from. One that offers the index has said it when it started."""
        if not self.said_public:
            say(index_job.WORKER_NOTICE)
            self.said_public = True

    def call(self, path: str, payload: Mapping[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            status, body = transport._json_request(self.api_url, "/v1/experimental-jobs" + path, method="POST", payload=dict(payload), api_token=self.api_token, timeout=30,
                                                     follow_redirects=False)
        except transport.TokenOriginError as error:  # also when this machine was paired with another Hub while the worker ran
            if path == "/claim":
                raise JobError(str(error)) from None
            raise Unreachable(str(error)) from None  # a finished result stays saved
        except (OSError, HTTPException, ValueError):
            raise Unreachable("the Hub cannot be reached") from None
        except transport.RunnerTokenInvalidError:
            if path == "/claim":
                raise
            if path.endswith("/heartbeat"):
                return 401, {}
            raise Unreachable("this machine is no longer paired") from None  # a finished result stays saved
        if status == 429 or status >= 500:
            raise Unreachable("the Hub is busy (HTTP %d)" % status)
        if 300 <= status < 400:
            raise Unreachable("the Hub sent this machine to another address (HTTP %d), which is not followed" % status)
        return status, body if isinstance(body, dict) else {}

    def claim(self, claim_id: str, offer: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The same claim_id gets the same job again, so a lost answer loses nothing."""
        status, body = self.call("/claim", {"claim_id": claim_id, **offer})
        if status >= 400:
            raise Refused(status)
        return body.get("job")

    def complete(self, job_id: str, claim_id: str, report: Mapping[str, Any], tries: int = 5, wait: float = 2.0) -> bool:
        """True only when the Hub confirms this job, this claim and exactly this report."""
        digest = lane._digest(report)
        for attempt in range(tries):
            with contextlib.suppress(Unreachable):
                status, body = self.call("/%s/result" % job_id, {"claim_id": claim_id, "report_sha256": digest, "report": report})
                if status == 200 and (body.get("job_id"), body.get("status"), body.get("report_sha256")) == (job_id, "completed", digest):
                    return True
                if status in (404, 409, 410):
                    raise ClaimEnded
                if status in (400, 413, 422):
                    raise JobError("the Hub did not accept the result (HTTP %d)" % status)
            time.sleep(wait * (attempt + 1))
        return False

    def settle(self, job_id: str, claim_id: str, action: str, reason: str, started: bool = True) -> bool:
        """Give the job back or report that it failed. False if the Hub may not know yet."""
        with contextlib.suppress(Unreachable):
            status, _body = self.call("/%s/%s" % (job_id, action), {"claim_id": claim_id, "reason": reason[:300], "started": started})
            return status not in (401, 403)
        return False


@contextlib.contextmanager
def _kept_alive(queue: Queue, job_id: str, claim_id: str, stop: Stop, held: Callable[[], bool] = lambda: False,
                progress: Callable[[], Optional[Mapping[str, Any]]] = lambda: None, say: Callable[[str], None] = lambda line: None):
    """Renew the lease. If the Hub says the claim is over, or someone stops this worker, stop the run.

    The lanes handle Ctrl-C themselves while they run, and may finish anyway. The wake-up
    socket hears every signal, so a request to stop is never lost. A hold that another worker of this machine wrote
    meanwhile (`held`) stops the run like a Ctrl-C. A heartbeat also says how far the run is, where `progress` knows it.
    A Hub that refuses that field gets the same heartbeat without it, and none with it again for this claim, which is
    said once, after the run: while it runs, its own lines are being caught.
    """
    done, (ear, mouth), refused = threading.Event(), socket.socketpair(), threading.Event()
    ear.setblocking(False)
    mouth.setblocking(False)

    def listen() -> None:
        with contextlib.suppress(BlockingIOError):
            heard = set(ear.recv(4096))
            # Once there is a reason, the SIGTERMs are our own. A Ctrl-C never is.
            if signal.SIGINT in heard or (signal.SIGTERM in heard and stop.reason is None):
                stop.asked = True
                stop.request("interrupted")

    def heartbeat(more: Mapping[str, Any]) -> int:
        return queue.call("/%s/heartbeat" % job_id, {"claim_id": claim_id, **more})[0]

    def beat() -> None:
        last = time.monotonic()
        while not done.wait(min(1.0, HEARTBEAT_SECONDS)):
            listen()
            if stop.reason is None and held():
                stop.request("interrupted")
            if stop.reason:  # repeated, because a run that is still starting does not listen yet
                os.kill(os.getpid(), signal.SIGTERM)  # the lanes turn this into an orderly stop
            elif time.monotonic() - last >= HEARTBEAT_SECONDS:
                last = time.monotonic()
                with contextlib.suppress(Unreachable):
                    now = None if refused.is_set() else progress()
                    status = heartbeat({"progress": dict(now)} if now else {})
                    if now and status in (400, 422):
                        refused.set()
                        status = heartbeat({})
                    if status in (401, 403):
                        stop.request("denied")
                    elif status in (404, 409, 410):
                        stop.request("lost")

    def interrupted(number: int, _frame: Any) -> None:
        if number == signal.SIGINT or stop.reason is None:
            stop.asked = True
            stop.request("interrupted")

    before = {number: signal.signal(number, interrupted) for number in (signal.SIGINT, signal.SIGTERM)}
    wakeup = signal.set_wakeup_fd(mouth.fileno(), warn_on_full_buffer=False)
    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        listen()
        signal.set_wakeup_fd(wakeup)
        ear.close()
        mouth.close()
        for number, handler in before.items():
            signal.signal(number, handler)
        if refused.is_set():
            say("this Hub does not take how far a run is, so it was told only that the job was held")


# What the worker says ---------------------------------------------------------------------------
# On this machine's own output. The desktop app shows none of these lines but the one that begins with "job xjob-".

def beginning(api_url: str, machine: index_job.Machine, types: List[str], offered: Mapping[str, Any], state: Path) -> List[str]:
    """Which Hub, which machine and what it offers. Of the Hub's address only the host is shown, because an address can hold a password."""
    hub = urllib.parse.urlsplit(api_url)
    label = None
    with contextlib.suppress(OSError, ValueError, AttributeError):
        label = pairing.resolve_runner_label()
    kinds = [name for name in types if name != index_job.JOB_TYPE or any(index_job.SETUP_KEY in setup for setup in offered.values())]
    offers = (["%d setup%s for %s" % (len(offered), "" if len(offered) == 1 else "s", ", ".join(kinds))] if offered and kinds else []) + (
        ["%s jobs that name their model" % index_job.JOB_TYPE] if machine.model_fetch and index_job.JOB_TYPE in types else [])
    lines = ["worker started: Hub %s%s, this machine is %s" % (hub.hostname, ":%d" % hub.port if hub.port else "", label or socket.gethostname()),
             "offers %s" % (" and ".join(offers) or "nothing now, and only finishes the job it has")]
    if index_job.JOB_TYPE in types:
        lines += ["also offers %s, a draft, because it was started with --offer-draft" % name for name in machine.drafts]
        lines.append("%s are kept in %s" % ("models and servers that it fetches" if machine.model_fetch else "servers that it fetches", index_job.files_folder(state, machine)))
        lines.append(index_job.WORKER_NOTICE)
    return lines


def asked_for(job: Any) -> str:
    """What a job asks, for the line that says it was taken. Nothing for a job that is refused: its words are not this worker's."""
    try:
        validate_job(job)
    except (JobError, ValueError, KeyError, TypeError):
        return ""
    what = [job["type"]]
    if job["type"] == index_job.JOB_TYPE:
        what += ([job["index"]] if job["index"] != index_job.definition.CURRENT else []) + ["tier %s" % index_job.tier_words(job)] + (["batch %d" % job["batch"]] if "batch" in job else [])
        what += ["%s %s" % (name.replace("_", " "), value) for name, value in job.get("settings", {}).items()]
        what += ["reasoning %s" % job["reasoning"]["asked"]] if "reasoning" in job else []
    else:
        what.append(job["panel"] if job["type"] == "public-benchmark" else job["workload"])
    model = job.get("model")
    return ": " + ", ".join([*what, "model %s" % (model.get("builtin") or model["label"]) if model else "setup %s" % job["setup"]])


def how_it_ended(job_id: str, status: str, reason: Optional[str]) -> str:
    said = {"completed": "delivered the report of job %s to the Hub", "failed": "failed job %s", "released": "gave job %s back to the queue",
            "interrupted": "gave job %s back to the queue: interrupted", "lost": "ended job %s: the Hub took it back, so nothing was sent",
            "unconfirmed": "the Hub has not confirmed how job %s ended, so the next claim tells it again"}[status] % job_id
    return "%s: %s" % (said, reason) if reason else said


class Seldom:
    """Says a line that comes back at every look no more often than every SAY_AGAIN_SECONDS. After a job everything is new."""

    def __init__(self, say: Callable[[str], None]) -> None:
        self.say = say
        self.last: Dict[str, float] = {}

    def __call__(self, line: str) -> None:
        now = time.monotonic()
        if line not in self.last or now - self.last[line] >= SAY_AGAIN_SECONDS:
            self.last[line] = now
            self.say(line)


def work_once(queue: Queue, setups: Mapping[str, Mapping[str, Any]], state: Path, cache: Path, say: Callable[[str], None], usable: Any = None,
              machine: index_job.Machine = index_job.Machine()) -> Dict[str, Any]:
    """Claim and finish at most one job. Returns what happened to it.

    With `usable` (--only-ready) the Hub hears only of work that could really run here now.
    OnHold while a program that a model wrote may still run here: then nothing is claimed.
    """
    LATCH.check()
    state.mkdir(parents=True, exist_ok=True, mode=0o700)
    if threading.current_thread() is not threading.main_thread():
        raise JobError("the worker must run in the main thread, or it could not be stopped")
    with file_lock(state / "worker.lock", blocking=False, busy_message="another experimental worker uses this folder"), contextlib.ExitStack() as folders:
        pending = state / "claim.json"
        claim_id = offered_devices = record = None
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            record = lane._load(pending)
            claim_id = record["claim_id"]
            offered_devices = record.get("devices")
        held = cleanup_hold.look(state, cache)
        if held.held:
            for one in held.records:  # the job that left it has failed. The Hub may not have heard
                if claim_id and one.get("claim_id") == claim_id and queue.settle(str(one.get("job_id")), claim_id, "fail", cleanup_hold.REASON):
                    pending.unlink()
                    break
            raise OnHold(held.words())
        # The folder for models is known by what it is from before the claim until the job has ended.
        # A folder that was named was resolved when the worker was started. A link that is in its place by now is not followed.
        kept = folders.enter_context(KeptFolder(machine.files or index_job.files_folder(state, machine).resolve(), own=machine.own_files or machine.files is None))
        machine = machine._replace(files=kept.path, kept=kept)
        types, offered, missing = offer_now(setups, usable, machine)
        # A job that names its model needs what a managed setup needs of this moment. "" is no setup's name, and stands for such jobs here.
        startable = {**offered, "": {"server": {"mode": "managed"}}} if machine.model_fetch and index_job.JOB_TYPE in types else offered
        ready, problem = sorted(startable), None  # an earlier claim has to be finished first
        if not re.fullmatch(r"[0-9a-f]{32}", str(claim_id)):
            if any(setup["server"].get("mode") == "managed" for setup in startable.values()):
                offered_devices = _device_key(_saved_cuda_mask())
            ready, problem = ready_now(startable)
            claim_id = uuid.uuid4().hex
            write_json_atomic(str(pending), {"claim_id": claim_id, "devices": offered_devices}, durable=True)  # kept until this claim is settled
        elif usable:
            ready = []  # the Hub continues an earlier claim anyway, and gives nothing new to one that it does not know
        try:
            LATCH.check()  # what is above can take a while
        except KeyboardInterrupt:
            if record is None:  # it was written down just now, and the Hub never heard of it
                pending.unlink()
            raise
        # Beside the names, what a capability index job has to fit here. A Hub that does not read it works as before.
        claimed = queue.claim(claim_id, {"types": types, "setups": sorted(offered), "ready": [name for name in ready if name],
                                         **index_job.offer(types, offered, machine, "" in ready)})
        if claimed is None:
            pending.unlink()
            problem = missing or (None if ready else problem)
            return {"claimed": False, "status": "busy", "reason": problem} if problem else {"claimed": False}
        job_id, stop = claimed["job_id"], Stop()
        if not re.fullmatch(r"[a-z0-9-]{8,64}", str(job_id)):
            raise JobError("the Hub sent an unexpected job id")
        say("job %s%s" % (job_id, asked_for(claimed.get("job"))))
        if isinstance(claimed.get("job"), dict) and claimed["job"].get("type") == index_job.JOB_TYPE:
            before = index_job.earlier_ending(state / job_id)
            if before:
                say("this machine had this job before: %s" % before)
            with contextlib.suppress(OSError):  # said. What this attempt comes to is another matter
                (state / job_id / index_job.STOPPED).unlink()
        status, reason = _finish(queue, claimed, claim_id, state / job_id, setups, cache, stop, say, offered_devices, usable, machine)
        if reason != cleanup_hold.REASON:  # that ending is said where it happens, and the way out of the hold stays the last line
            say(how_it_ended(job_id, status, reason))
            held = cleanup_hold.look(state, cache)
            if stop.halt and held.held:  # another worker's, which stopped this job
                say(held.words())
        if status != "unconfirmed":
            pending.unlink()
        return {"claimed": True, "job_id": job_id, "status": status, **({"reason": reason} if reason else {}), "stop": stop.halt, **({"asked_to_stop": True} if stop.asked else {})}


def _finish(queue: Queue, claimed: Mapping[str, Any], claim_id: str, folder: Path, setups: Mapping[str, Mapping[str, Any]], cache: Path, stop: Stop,
            say: Callable[[str], None], offered_devices: Optional[str], usable: Any = None,
            machine: index_job.Machine = index_job.Machine()) -> Tuple[str, Optional[str]]:
    """Run the job, or finish what an earlier attempt left, and tell the Hub. Returns (status, reason)."""
    job_id, failed = claimed["job_id"], folder / "failed.json"
    state = folder.parent
    try:
        job = validate_job(claimed["job"])
        folder.mkdir(exist_ok=True, mode=0o700)
        if failed.is_file() and not (folder / "result.json").is_file():  # it failed before, and the Hub did not hear about it
            why = lane._load(failed)["reason"]
            if why == cleanup_hold.REASON:  # ending the hold takes this file away, so nobody has looked: the hold itself could not be written then
                raise lane.CleanupUnconfirmed("an earlier attempt of this job may have left a program of the model running")
            raise JobError(why)
        if (folder / "job.json").is_file() and lane._load(folder / "job.json") != job:
            raise JobError("the Hub changed a job this Runner already started")
        write_json_atomic(str(folder / "job.json"), job, durable=True)
        if usable and not (folder / "result.json").is_file():  # a claim from before, and something is gone since
            types, offered, _missing = usable.now()
            if job["type"] not in types or ("setup" in job and job["setup"] not in offered):
                raise lane.HarnessError("not started: this machine is not ready for this job")
        managed = "model" in job or setups.get(job["setup"], {}).get("server", {}).get("mode") == "managed"
        mask = None
        if managed and not (folder / "result.json").is_file():
            mask = _saved_cuda_mask()
            key = _device_key(mask)
            saved = folder / "devices.json"
            if offered_devices not in (None, key) or (saved.exists() and lane._load(saved) != key):
                raise JobError("GPU selection changed during this job. Queue it again.")
            if not saved.exists():
                if job["type"] == "public-benchmark" and any(folder.glob("run-*/run.json")):
                    raise JobError("The earlier panel has no saved GPU selection. Queue it again.")
                write_json_atomic(str(saved), key, durable=True)
        run_says = index_job.Progress(say, folder / "index" / "runs") if job["type"] == index_job.JOB_TYPE else say
        with _worker_devices(mask), _kept_alive(queue, job_id, claim_id, stop, lambda: cleanup_hold.present(state, cache), lambda: getattr(run_says, "now", None), say):
            try:
                report = run_job(job, folder, setups, cache, run_says, machine)
            except lane.CleanupUnconfirmed as error:  # known before anything else can fail, also what ends the run around it
                queue.left = cleanup_hold.entry(state, cache, job_id, claim_id, str(error), error.pids)
                raise
        if stop.reason == "denied":
            return "unconfirmed", ACCESS_REFUSED
        if stop.reason == "lost":
            return "lost", None
        if job["type"] == index_job.JOB_TYPE:
            queue.say_public(say)
            report = index_job.for_the_hub(report)
        if queue.complete(job_id, claim_id, report):
            return "completed", None
        say("the Hub did not confirm the result; it is saved and will be sent again")
        return "unconfirmed", None
    except ClaimEnded:
        return "lost", None
    except (InterruptedError, RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        if isinstance(error, lane.CleanupUnconfirmed) and queue.left is None:
            queue.left = cleanup_hold.entry(state, cache, job_id, claim_id, str(error), error.pids)
        if queue.left is not None:
            return _left_running(queue, queue.left, failed, stop, say)
        if stop.reason == "denied":
            return "unconfirmed", ACCESS_REFUSED
        if stop.reason == "lost":
            return "lost", None
        if stop.reason == "interrupted" or isinstance(error, InterruptedError):
            stop.request("interrupted")
            return ("interrupted" if queue.settle(job_id, claim_id, "release", "interrupted") else "unconfirmed"), None
        reason = reason_text(error)
        say(str(error))
        if isinstance(error, index_job.OutOfRoom):  # as after Ctrl-C it can go on, so it is given back and not failed. An attempt that asked nothing is none
            with contextlib.suppress(OSError):
                write_json_atomic(str(folder / index_job.STOPPED), {"reason": reason}, durable=True)
            return ("released" if queue.settle(job_id, claim_id, "release", reason, started=error.asked) else "unconfirmed"), reason
        if reason.startswith("not started: "):
            return ("released" if queue.settle(job_id, claim_id, "release", reason, started=False) else "unconfirmed"), reason
        with contextlib.suppress(OSError):
            write_json_atomic(str(failed), {"reason": reason}, durable=True)
        return ("failed" if queue.settle(job_id, claim_id, "fail", reason) else "unconfirmed"), reason


def _left_running(queue: Queue, left: Mapping[str, Any], failed: Path, stop: Stop, say: Callable[[str], None]) -> Tuple[str, str]:
    """The end of a job after which a program of the model may still run. `queue.left` holds this process from before the first step here
    that can fail, and lets go only when the hold is on the disk, where a person can end it."""
    # No interruption, also where one came with it: the job must not come back by itself. The hold is there before the Hub hears anything.
    stop.request("interrupted")  # the worker ends here
    job_id, claim_id = left["job_id"], left["claim_id"]
    written = cleanup_hold.keep(left)
    words = cleanup_hold.look(Path(left["state"]), Path(left["cache"])).words() if written else cleanup_hold.unwritten_in_words(left)
    if written:
        queue.left = None
    with contextlib.suppress(OSError):
        write_json_atomic(str(failed), {"reason": cleanup_hold.REASON}, durable=True)
    say(left["problem"])
    say(how_it_ended(job_id, "failed", cleanup_hold.REASON))
    say(words)
    if not written:
        say("the hold could not be written down, so do not start the worker again before you have checked")
    if stop.reason in ("denied", "lost"):
        return ("unconfirmed" if stop.reason == "denied" else "lost"), cleanup_hold.REASON
    return ("failed" if queue.settle(job_id, claim_id, "fail", cleanup_hold.REASON) else "unconfirmed"), cleanup_hold.REASON


# Command line -----------------------------------------------------------------------------------

def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--setups", help="JSON file that says which model and server each setup name means. It stays on this machine. "
                                         "Needed to run jobs unless --capability-index is given.")
    parser.add_argument("--capability-index", action="store_true", help="Also run capability index jobs that name their own model: a built-in one, or a GGUF file on Hugging Face "
                                                                        "at a fixed revision with its SHA-256. This machine fetches the file.")
    parser.add_argument("--offer-draft", action="append", metavar="INDEX", help="Also offer and run this draft of the capability index, by its full name. May be given more than once. "
                                                                                "Without it no draft is offered. No setting or environment variable does the same.")
    parser.add_argument("--files", metavar="DIR", help="Folder for the models and servers that the capability index run fetches. A model that is already there is used. It has to be there already. "
                                                       "Default: capability_index_files in the --state folder.")
    parser.add_argument("--state", help="Folder for jobs and results. Default: ~/.infergrade/experimental-jobs")
    parser.add_argument("--api-url", help="Defaults to the paired Hub.")
    parser.add_argument("--only-ready", action="store_true", help="Offer the Hub only setups that Runner starts itself and benchmarks that are prepared. Looked up again before each job.")
    parser.add_argument("--once", action="store_true", help="Run at most one job, then stop.")
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--clear-hold", nargs="?", const=True, default=False, metavar="HOLD", help="Run no job. End the hold after a program that a model wrote may have been left running. "
                                                                                                 "Check and end what the worker named first, and give the name that it printed for the hold: if anything was added since, nothing ends.")


def clear_hold(state: Path, cache: Path, shown: Optional[str] = None) -> int:
    if shown is None:
        now = cleanup_hold.look(state, cache)
        if now.held:  # whoever ends it has to have seen what it is
            print("nothing was ended, because the hold has to be named\n%s" % now.words(), file=sys.stderr)
            return 3
    try:
        ended = cleanup_hold.clear(state, cache, shown or "")
    except cleanup_hold.Changed as error:
        print("%s\n%s" % (error, error.now.words()), file=sys.stderr)
        return 3
    for one in ended:
        print("was held since %s by %s: %s" % (one.get("at"), one.get("job_id"), one.get("problem")), file=sys.stderr)
    print("the hold has ended; the worker can be started again" if ended else "there is no hold on this machine", file=sys.stderr)
    return 0


def command(args: argparse.Namespace, api_url: str) -> int:
    say = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    state = Path(args.state).expanduser() if args.state else Path.home() / ".infergrade" / "experimental-jobs"
    files = getattr(args, "files", None)
    machine = index_job.Machine(Path(files).expanduser().resolve() if files else None, bool(getattr(args, "capability_index", False)),
                                tuple(dict.fromkeys(getattr(args, "offer_draft", None) or ())))
    try:
        if getattr(args, "clear_hold", False):
            return clear_hold(state, lane.default_cache(), None if args.clear_hold is True else args.clear_hold)
        LATCH.begin()
        # This CLI runs in its own process. Keep transport precedence, but
        # consume all three variables before any helper inherits the environment.
        run_token = os.environ.pop("INFERGRADE_RUN_TOKEN", "").strip()
        hub_token = os.environ.pop("INFERGRADE_HUB_TOKEN", "")
        api_token = os.environ.pop("INFERGRADE_API_TOKEN", "")
        queue = Queue(api_url, run_token or hub_token or api_token)
        if machine.files and not machine.files.is_dir() and not (state / "claim.json").is_file():  # an earlier claim may have a result to send
            raise JobError("there is no folder at %s. Make it, or name another one with --files" % machine.files)
        if not args.setups and not machine.model_fetch:
            raise JobError("give --setups, or --capability-index to run the capability index jobs that name their own model")
        setups = load_setups(Path(args.setups)) if args.setups else {}
        usable = None
        if getattr(args, "only_ready", False):
            from .experimental_setup import Usable  # it imports this module

            usable = Usable(setups, lane.default_cache(), machine)
        for name in machine.drafts:
            wrong = index_job.draft_problem(name)
            if wrong:
                raise JobError("--offer-draft: %s" % wrong)
        types, offered, problem = offer_now(setups, usable, machine)
        if machine.drafts and index_job.JOB_TYPE not in types and not problem:
            raise JobError("--offer-draft needs a worker that runs the capability index: --capability-index, or a setup that allows it")
        if problem and not (state / "claim.json").is_file():  # an earlier claim may have a result to send
            raise JobError(problem)
        for line in beginning(api_url, machine, types, offered, state):
            say(line)
            if line == index_job.WORKER_NOTICE:
                queue.said_public = True
        seldom = Seldom(say)
        while True:
            try:
                outcome = work_once(queue, setups, state, lane.default_cache(), say, usable, machine)
            except Unreachable as error:
                if args.once:
                    raise
                seldom("%s; trying again" % error)
                outcome = {"claimed": False, "unreachable": True}
            if args.once or outcome.get("stop"):
                print(json.dumps({key: value for key, value in outcome.items() if key not in ("stop", "asked_to_stop")}))
                return 130 if outcome.get("status") == "interrupted" else {"failed": 4, "released": 3, "busy": 3, "lost": 3, "unconfirmed": 3}.get(outcome.get("status", ""), 0)
            if outcome.get("claimed"):
                seldom.last.clear()
            elif not outcome.get("status") and not outcome.get("unreachable"):
                seldom("waiting for jobs")
            if outcome.get("status") in ("busy", "released"):
                seldom("waiting: %s" % outcome["reason"])
                LATCH.pause(max(60.0, args.poll_seconds))
            elif outcome.get("status") != "completed":
                LATCH.pause(max(1.0, args.poll_seconds))
    except KeyboardInterrupt:
        return 130
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

