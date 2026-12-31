"""Experimental: send the report of a finished capability index run, made by hand, to the paired Hub.

`infergrade capability-index deliver --output <run folder>`. A run that the Hub queued sends its report itself
(`capability_index_job`). One that somebody started in a terminal has no job, so a description of the run goes with its
report in the job's place: what a job would have asked, and what a job cannot ask but a run by hand can (one fixed reply
limit, a batch asked again with another seed). The Hub reads the report against that description as it reads a job's result.

The report is built again from the folder's own records, as `report` builds it, and nothing is written into the folder.
A reason that names a path or an account is left out whole, as in a job's report. See docs/capability-index.md.
"""
from __future__ import annotations

import argparse
import contextlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import socket
import sys
from typing import Any, Dict, Mapping, Tuple

from . import capability_index_job as index_job, pairing, public_harness as lane, split_model, transport
from .paths import runner_root
from .process_locks import file_lock

ROUTE = "/v1/experimental-deliveries"
SECONDS = 120  # for one report of at most 4 MB
NOT_PAIRED = "this machine is not paired with a Hub. Open https://infergrade.com/?tab=setup and pair it with `infergrade pair`, then deliver again"
NOT_TAKEN = "this Hub does not take delivered reports yet. The run stays as it is in its folder"
WITHHELD = "withheld"  # the word that the Hub has for a name that is not told
NAMES = ("report.setup.model.file", "report.setup.model.label", "report.measured_on.model_file")
NAMES_WITHHELD = ("the model's file name and label are sent as `withheld`. An earlier version of Runner began this folder, and it could take a part of a download address, and a key in it, for a name. "
                  "The model's digest and all results are sent as they are")
AGAIN = "Nothing is lost: the same command sends it again"
NOT_AGREED = "nothing was sent, because nobody said yes. The run stays in %s. Type yes when asked, or give --yes where nobody can answer"
IN_USE = "an index run is using %s. Deliver it when that run has ended"


def _refuse(index: Any, sentence: str) -> None:
    raise index.IndexError_(sentence)


def _held(path: Path) -> bool:
    """Whether another process holds this lock. The file is only looked at: a folder without it is not given one."""
    if not path.is_file():
        return False
    try:
        with file_lock(path, blocking=False):
            return False
    except RuntimeError:
        return True


def _in_use(output: Path, index: Any) -> bool:
    """A run holds the folder's own lock from its beginning to its end. One of an earlier version holds only its benchmark's, while that is asked."""
    return _held(output / index.RUNNING) or any(_held(path) for path in sorted((output / "runs").glob("*/.lock")))


def finished(output: Path, index: Any) -> Dict[str, Any]:
    """The report of this folder as `report` would write it now, or a refusal. Nothing is written.

    Partial is no reason to refuse: such a report says what it lacks.
    """
    saved = output / "index-run.json"
    try:
        if not saved.is_file():
            _refuse(index, "there is no index run in %s" % output)
        if _in_use(output, index):
            _refuse(index, IN_USE % output)
        before = saved.read_bytes()
        report = json.loads(json.dumps(index.read_run(output)))
        report["setup"] = index.with_measured_size(output, report["setup"])
        notes = json.loads(before).get("notes", {})
        if saved.read_bytes() != before or _in_use(output, index):
            _refuse(index, IN_USE % output)
    except (OSError, ValueError) as error:
        _refuse(index, "%s cannot be read: %s" % (output, getattr(error, "strerror", None) or error))
    names = {name: spec["name"] for name, spec in index.COMPONENTS.items()}
    unsettled = [names.get(name, name) for name, note in notes.items() if index.UNSETTLED in note]
    if unsettled:
        _refuse(index, "programs of %s may still run, so that benchmark is not settled. Run the same `run` command again first" % ", ".join(unsettled))
    if not any(row.get("answered") or row.get("score") is not None for row in (*report["components"], *report["extension"]["components"])):
        _refuse(index, "no benchmark in %s has an answer yet, so there is nothing to deliver" % output)
    # The time of writing is the one thing that differs between two reports of the same records. Where the report in the folder is this one, its time stands.
    with contextlib.suppress(OSError, ValueError, TypeError, AttributeError, KeyError):
        there = json.loads((output / "index-report.json").read_text(encoding="utf-8"))
        if {**there, "written": None} == {**report, "written": None} and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", there["written"]):
            report["written"] = there["written"]
    return report


def described(report: Mapping[str, Any], index: Any) -> Dict[str, Any]:
    """What stands in the place of a job: the run in the Hub's own words for one. Names, numbers and the link to the model's card.

    The index is the one that the report is read with, which is not always the one the run was asked under. The report says that itself.
    """
    setup = report["setup"]
    try:
        rising = {**(setup.get("reply_ceilings") or {}), **(setup.get("reply_ladders") or {})}  # whose limit goes up
        # One fixed limit is said also where it is the number that the index begins with: the index would have gone on from there.
        fixed = {name: limit for name, limit in setup["reply_limits"].items() if name in setup["panels"] and name not in rising
                 and (limit != index.COMPONENTS[name]["reply"] or index.COMPONENTS[name].get("reply_ceiling"))}
        return {"index": report["index"]["index"], "tier": setup["tier"], "protocol": setup["protocol"], "sampler": setup["model"]["sampler"], "slots": setup["slots"],
                "limits": {"component_wall_seconds": int(setup["hours"] * 3600)}, "model": {"label": setup["model"]["label"], **({split_model.FIELD: setup["model"][split_model.FIELD]} if split_model.FIELD in setup["model"] else {"sha256": setup["model"]["sha256"]})},
                **({"batch": setup["batch"]} if setup.get("batch") else {}), **({"round": setup["round"]} if setup.get("round", 1) > 1 else {}), **({"reply_limits": fixed} if fixed else {})}
    except KeyError as error:
        raise index.IndexError_("the saved run has no %s, which the Hub needs. An earlier version made it; ask that model again in a new folder" % error) from None


def without_this_machine(report: Mapping[str, Any], output: Path) -> Dict[str, Any]:
    """The report without local folders and names, by the function that a job's report goes through. That also leaves out the paths and
    the account of another machine, where a run was copied here."""
    folders = (Path.home(), output, output.parent, runner_root(), lane.default_cache())
    return index_job.without_local_folders(report, folders, (Path.home().name, os.environ.get("USER"), os.environ.get("LOGNAME"), socket.gethostname()))


def send(api_url: str, body: Mapping[str, Any], index: Any) -> Dict[str, Any]:
    """The Hub's receipt. A refusal is passed on in the Hub's own sentence. No token is ever in one of these sentences."""
    try:
        status, answer = transport._json_request(api_url, ROUTE, method="POST", payload=dict(body), timeout=SECONDS, follow_redirects=False)
    except transport.RunnerTokenInvalidError as error:
        _refuse(index, str(error))
    except transport.InsecureApiUrlError as error:
        _refuse(index, str(error))
    except (OSError, HTTPException, ValueError):
        _refuse(index, "the Hub cannot be reached, or its answer was lost. " + AGAIN)
    answer = answer if isinstance(answer, dict) else {}
    said = "".join(mark if mark.isprintable() else " " for mark in transport._api_error_detail(answer))[:600].strip()
    if status in (404, 405):
        _refuse(index, NOT_TAKEN)
    if status == 401:
        _refuse(index, "the Hub does not know this machine as a paired Runner. Pair it again with `infergrade pair`, then deliver again")
    if status == 429 or status >= 500:
        _refuse(index, "the Hub does not take it now: %s. %s" % (said or "HTTP %d" % status, AGAIN))
    if status != 200:
        _refuse(index, "the Hub did not take the report: %s" % (said or "HTTP %d" % status))
    # The same run delivered before may be kept with the time of an earlier report, and so under another digest.
    if answer.get("status") != "completed" or not re.fullmatch(r"[A-Za-z0-9_-]{8,80}", str(answer.get("job_id"))) \
            or not (answer.get("already_delivered") is True or answer.get("report_sha256") == body["report_sha256"]):
        _refuse(index, "the Hub did not confirm the report. " + AGAIN)
    return answer


def without_model_names(report: Mapping[str, Any], saved: Mapping[str, Any], index: Any) -> Dict[str, Any]:
    """The report without its model's file name and label, for a folder of which nothing shows that they are no part of an address (`names_known`). The model's digest and size stay, and they
    say which file it was.

    A sentence that has one of the two in it goes whole. A link to a model card stays also where its repository is called like the model: a Hugging Face file at a full commit is public by
    itself, and the run refused every other link for a sampler. So does the repository that the file is from, which is recorded only with a full commit. Any other field of a fixed kind is refused, because a word in its place would say something else, or nothing that the Hub reads."""
    names = {name for name in (*(saved["model"].get(key) for key in ("file", "label")), report["setup"]["model"].get("file"), report["setup"]["model"].get("label")) if isinstance(name, str)}
    told = {name for name in names if len(name) >= 6 and not name.isalpha()}  # a plain word can stand in any sentence and mean nothing of the model
    ours = {one[key] for one in index.MODELS.values() for key in ("label", "file")}  # Runner's own words for the files that it lists

    def walk(value: Any, key: str, at: str) -> Any:
        if isinstance(value, dict):
            return {name: walk(one, name, "%s.%s" % (at, name)) for name, one in value.items()}
        if isinstance(value, list):
            return [walk(one, key, at) for one in value]
        if at in NAMES and value is not None:
            return WITHHELD
        if not isinstance(value, str) or not any(name in value for name in told) or value in ours and at.startswith("report.setup.customer."):
            return value
        if key == "source" and index_job.is_a_pinned_link(value) or at == "report.setup.model.source.repository" and index_job.is_a_repository(value):
            return value
        if index_job.is_a_field(key):
            _refuse(index, "%s of this report has the model's file name or label in it. An earlier version of Runner began this folder, and it could take a part of a download address, and a key in it, for a name. "
                           "So the report is not sent. Ask that model again in a new folder" % at)
        return WITHHELD
    return walk(report, "", "report")


def refuse_an_address(body: Mapping[str, Any], index: Any) -> None:
    """A name of the model that still has a part of an address in it is not sent: a key can stand there. The refusal does not repeat it."""
    report = body["report"]
    setup = report["setup"]
    held = [("setup.model.file", setup["model"].get("file")), ("setup.model.label", setup["model"].get("label")),
            ("setup.customer.label", (setup.get("customer") or {}).get("label")), ("measured_on.model_file", (report.get("measured_on") or {}).get("model_file")),
            ("run.model.label", body["run"]["model"]["label"])]
    for field, value in held:
        if isinstance(value, str) and (re.search(r"[?#]", value) or re.search(r"://|:[^/]*@", value)):
            _refuse(index, "%s of this report has a part of an address in it, and a key can stand there, so it is not sent. Ask that model again in a new folder, with a plain label" % field)


def prepared(output: Path, index: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """What is sent for this folder, and the same report with this machine's own folders and names in it. Neither has a name of the model that could be a part of an address.
    The folder itself is not changed."""
    report = finished(output, index)
    saved = json.loads((output / "index-run.json").read_text(encoding="utf-8"))["setup"]
    report = report if index.names_known(saved) else without_model_names(report, saved, index)
    sent = index_job.for_the_hub(without_this_machine(report, output))
    body = {"run": described(sent, index), "report": sent, "report_sha256": lane._digest(sent)}
    refuse_an_address(body, index)
    return body, report


def agreed() -> bool:
    """A person's yes at the terminal. Where nobody can answer it is a no."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        return input("Send it? Type yes: ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def deliver(args: argparse.Namespace, index: Any) -> int:
    try:
        api_url = pairing.resolve_runner_api_url(args.api_url)
        paired = bool(api_url) and transport.require_token_for(transport.require_secure_api_url(api_url))
    except transport.InsecureApiUrlError as error:  # also where the saved pairing's token would go to another Hub than its own
        _refuse(index, str(error))
    except (OSError, ValueError, AttributeError):
        api_url, paired = None, False
    if not api_url or not paired:
        _refuse(index, NOT_PAIRED)
    output = Path(args.output).expanduser().resolve()
    body, report = prepared(output, index)
    asked = [row["name"] for row in (*report["components"], *report["extension"]["components"])]
    print("delivering %s, tier %s: %s" % (report["setup"]["model"]["label"], index.tier_shown(report["setup"]["tier"]), ", ".join(asked)), flush=True)
    if report["setup"]["model"]["label"] == WITHHELD:
        print(NAMES_WITHHELD, flush=True)
    print(index_job.DELIVER_NOTICE, flush=True)
    if not args.yes and not agreed():
        _refuse(index, NOT_AGREED % output)
    receipt = send(api_url, body, index)
    print("%s: result %s" % ("the Hub has this report already" if receipt.get("already_delivered") is True else "the Hub keeps the report", receipt["job_id"]))
    page = receipt.get("page")
    if isinstance(page, str) and re.fullmatch(r"/[\w./?=&-]{1,200}", page, re.ASCII):
        print("to see it, sign in to the Hub and open %s" % page)
    return 0
