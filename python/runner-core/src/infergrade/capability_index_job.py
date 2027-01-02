"""Experimental: one run of the capability index as a job of the experimental worker.

The index run is `capability_index`, in this package, and what it reads beside the package is listed by
`capability_index_files`. This module loads the run when a job needs it, calls it through its command line (`main`)
and hands back the report it wrote. It asks no question, reads no answer and adds nothing up. A job runs the
benchmarks of its tier, or of one batch of the quick tier, and nothing else: none that runs only on request, and no
other reply limit, unless its `settings` name one.

`settings` changes exactly one setting of the reference run: `{"thinking": "off"}`, or `{"reply_limit": TOKENS}` for every
benchmark that is asked. A job without it is what it was before there was one.

The model is that of a setup of this machine, or one that the job names itself (`model`): a built-in model of the run,
or one GGUF file on Hugging Face at a fixed revision with its SHA-256, or all the files of one that is split into parts
(`split_model`). Such files are fetched and checked by the run's own code, and only where the worker's owner allowed it (`Machine.model_fetch`).

`reasoning` is how the reference run asks a model file that Runner does not list to think: with the switch on, or at the highest of the levels that its maker
declares, with the page that says so. It changes no setting of the index, and a job without it is asked as before. A job can have both: then `reasoning` is the
reference that `settings` changes.

A job for the index beside the current one (capability-index-v0.2.1) is of a model file where InferGrade could not establish the maker's settings. It has no field of its own: it names the file by its link and
quotes the sampler from that very file's header, which the run holds to the header of the file that it fetched (`capability_index_file_settings`). Where the header names no usable one, its
sampler has `defaults` in the place of `source`: the step S4, the build and the record of the server's own defaults (`llama_cpp_sampler_defaults`).

It also says what a worker can run, for the Hub: `offer` names the indexes with their tiers, the setups that allow
the index, the format of the report and the options a job may use here, so that the Hub does not hand out a job that
would fail here.

Every refusal is a `HarnessError`. As with the lane's own, the words before the first ": " go to the Hub and the
rest stays in this worker's output, because a sentence of another program can name a folder of this machine.
See docs/hub-jobs.md.
"""
from __future__ import annotations

import contextlib
import copy
import datetime
import functools
import importlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import urllib.parse
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from . import capability_index_batches as batches, capability_index_definition as definition, capability_index_evidence as evidence, capability_index_file_settings as file_settings, capability_index_files as files, cleanup_hold, cuda_device_policy, llama_cpp_builds, llama_cpp_sampler_defaults as sampler_defaults, metal_memory, pinned_files, public_harness as lane, split_model
from .atomic_json import write_json_atomic
from .kept_folder import Gone, KeptFolder
from .paths import runner_root

JOB_TYPE = "capability-index"
PROTOCOL = "reference_v1"  # thinking on, the sampler from the model's card
SETUP_KEY = "capability_index"  # a setup with this entry may run the index
FILES = "capability_index_files"  # beside the job folders, for all of them. No job id has an underscore
# Said before anything can be sent. True for every account: a Hub can have private results enabled for some, which Runner cannot know.
OPEN = "Index results are public there once its public index is open; until then only your account can see it. "  # true in both states of a Hub, which Runner does not ask
SHOWN = ("Of a public result anyone can read its scores, the model file, how it was asked and the kind of machine, whatever it scored. Your name, this machine's name and the model's answers are never shown. "
         "The report also tells InferGrade which questions were answered right, by their place in the benchmark and without their text: that is used to compare runs and is not shown. "
         "For public runs, InferGrade may ask Hugging Face about the repository and revision in your report and check the file's digest and size to show its name.")
WORKER_NOTICE = ("This worker sends each finished index run to InferGrade. " + OPEN + SHOWN + " A run that is started and brings no result can be listed too, without numbers. "
                 "To keep a run to yourself, run it by hand: `infergrade capability-index run` sends nothing.")
DELIVER_NOTICE = ("This sends the report to InferGrade. " + OPEN + SHOWN + " It cannot be deleted there, only retracted. To keep it to yourself, stop here: nothing was sent, "
                  "and a run that is not delivered sends nothing.")
NOT_CARRIED = "this copy of Runner does not carry the capability index run"
NOT_ALLOWED = "no setup allows the capability index"
_REFUSAL = "capability index: "  # how the run's command line begins the sentence it ends with
_SOURCE = re.compile(r"https://huggingface\.co/[\w.-]+/[\w.-]+/blob/[0-9a-f]{40}/[\w./-]+", re.ASCII)
MOST_AT_ONCE = 16  # the run's own `--slots 1-16`
MOST_MODEL_BYTES = 1_000_000_000_000
SETTINGS = ("reply_limit", "thinking")  # what a job may change, one of them at a time
LEAST_REPLY, MOST_REPLY = 64, 65536  # the run's own `--reply-limit`
PROMPT_ROOM = 8192  # the run's own: what a context has beside the reply, for the question
COMPONENT_SECONDS = int(evidence.HOURS * 3600)  # the index's own time limit for one benchmark. Another one is a setting that was given too
NOT_AS_ASKED = "the run was not asked with the setting that the job names"
REASONING = ("asked", "levels", "source")  # the fields of a job's `reasoning`
LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")  # what a level can be called there, the lowest first: word for word `settings_rule.LEVELS`, which no module imports
NOT_ASKED_SO = "the run was not asked to reason as the job says"
NO_RECORD = "the folder of this job holds answers without the record of how they were asked"
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{64}")
_WRONG_SHA = "model.sha256 must be the 64 hexadecimal digits of the file's SHA-256"
# One GGUF file at a fixed revision. Narrower than the run's own `_HF_FILE`, which also takes a branch and any file.
_MODEL_URL = re.compile(r"https://huggingface\.co/[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*/resolve/[0-9a-f]{40}/(?:[\w+-][\w.+-]*/)*[\w+-][\w.+-]*\.gguf", re.ASCII)
_ONE_OF_SEVERAL = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.ASCII)
# The run's own sentences for what is known here, by a part of them, and the fixed words the Hub gets instead.
_KNOWN = (("an incomplete copy was left", "a fetched file could not be copied to its place on this machine's disk"),
          ("need Python", "the benchmark tools need a newer Python than this machine has"),
          ("cannot make an environment", "the Python on this machine cannot make an environment for the benchmark tools"),
          *((one, one) for one in file_settings.WORDS),
          ("is not the one its sha256 names", "the model file is not the one the setup names"),
          ("there is no model file", "the model file of the setup is not there"),
          ("the server exited while loading the model", "the server exited while loading the model"),
          ("holds a run with another setup", "the folder of this job holds a run with another setup"),
          ("has no server for this kind of machine", "the pinned llama.cpp build has no server for this kind of machine yet"),
          ("run of another server", "the folder of this job holds a run of another llama.cpp build"))


class Machine(NamedTuple):
    """What this worker was started with, beside its setups."""
    files: Optional[Path] = None  # where the run keeps the models and servers it fetches. None: beside the job folders
    model_fetch: bool = False  # whether a job may name a model that this machine then fetches
    drafts: Tuple[str, ...] = ()  # the drafts of the index that its owner named when the worker was started. No other is offered or run
    own_files: bool = False  # whether `files` is Runner's own folder, which it may make. Without `files` it always is
    kept: Optional[KeptFolder] = None  # that folder as it was when the job was claimed. Nothing is written into another one


# What a Hub may ask for ---------------------------------------------------------------------------

def sampler_problem(value: Any) -> Optional[str]:
    """Why this is not a sampler quoted from a model card, or None. Word for word the Hub's rule for a job.

    It allows nothing that the lane's own `_check_sampler` refuses. The source is a citation: neither side opens it.
    """
    if not isinstance(value, dict) or set(value) != {"settings", "source"} or not isinstance(value["settings"], dict) or not isinstance(value["source"], str):
        return "sampler must have exactly settings and source"
    if len(value["source"]) > 300 or not _SOURCE.fullmatch(value["source"]):
        return "sampler.source must be a Hugging Face file link at a fixed revision"
    return _settings_problem(value["settings"])


def job_sampler_problem(job: Mapping[str, Any]) -> Optional[str]:
    """Why a job's sampler is refused, or None: `sampler_problem`, and for the index of files without their maker's settings also the other form, `{"settings", "defaults"}`. That one
    names the defaults of a pinned server by their build and record, and no page: the link of the job's model says which file is asked, and is no citation of a server."""
    value = job["sampler"]
    if not definition.without_a_maker(_definition(job["index"])):
        return sampler_problem(value)
    if not isinstance(value, dict) or set(value) not in ({"settings", "source"}, {"settings", "defaults"}):
        return "sampler must have exactly settings and source, or settings and defaults"
    if not sampler_defaults.names_them(value):
        return sampler_problem(value)
    if not isinstance(value["settings"], dict):
        return "sampler.settings must be an object"
    return sampler_defaults.named_problem(value["defaults"]) or (None if set(value["settings"]) == set(lane.SAMPLER_RANGES) else "a sampler with defaults names every one of the seven settings") \
        or _settings_problem(value["settings"])


def _settings_problem(settings: Mapping[str, Any]) -> Optional[str]:
    if set(settings) - set(lane.SAMPLER_RANGES) or "temperature" not in settings:
        return "sampler.settings needs temperature, and allows only: %s" % ", ".join(sorted(lane.SAMPLER_RANGES))
    for name, setting in settings.items():
        low, high = lane.SAMPLER_RANGES[name]
        if type(setting) not in (int, float) or not low <= setting <= high or round(setting, 3) != setting:
            return "sampler.settings.%s must be between %s and %s, with at most three decimals" % (name, low, high)
    return None


def _definition(index: str) -> Dict[str, Any]:
    """The definition file of an index that this Runner has, as it is, or nothing."""
    try:
        found = lane._load(runner_root() / "runtime" / "capability_index" / (index + ".json"))
        return found if found["index"] == index else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _batch_words(found: Mapping[str, Any]) -> str:
    return "a batch goes with the %s tier only" % definition.tier_name(found, definition.first_tier(found))


def tier_words(job: Mapping[str, Any]) -> str:
    """A job's tier as a person reads it. The job holds its id."""
    found = _definition(job["index"])
    return definition.tier_name(found, job["tier"]) if found else job["tier"]


def known_tiers(index: str) -> Tuple[str, ...]:
    """The tiers of an index whose definition this Runner has, by their stored ids. None for an index it does not have."""
    return tuple(_definition(index).get("tiers") or ())


def model_problem(value: Any, sampler: Any) -> Optional[str]:
    """Why a job may not name this model, or None. Word for word the Hub's rule for a job.

    The job's own `sampler` is what the run samples with. A model may repeat it, and then it must be the same. A built-in model comes with
    the SHA-256 that the Hub read in this worker's offer. A job from a Hub before that has the name alone, and stays valid.
    """
    if isinstance(value, dict) and "builtin" in value and set(value) <= {"builtin", "sha256"}:
        if not isinstance(value["builtin"], str) or not _NAME.fullmatch(value["builtin"]):
            return "model.builtin must be the plain name of a built-in model"
        return None if "sha256" not in value or isinstance(value["sha256"], str) and _SHA.fullmatch(value["sha256"]) else _WRONG_SHA
    split = isinstance(value, dict) and split_model.FIELD in value  # in the place of the one file's url, sha256 and size_bytes
    needed = {"label", split_model.FIELD} if split else {"label", "url", "sha256", "size_bytes"}
    if not isinstance(value, dict) or not needed <= set(value) <= {*needed, "sampler"}:
        return "model must have builtin, with or without sha256, or label, url, sha256 and size_bytes, with or without a sampler. A model that is split into several files has split_manifest in the place of url, sha256 and size_bytes"
    if not isinstance(value["label"], str) or not _NAME.fullmatch(value["label"]):
        return "model.label is not a plain name"
    if split:
        problem = split_model.problem(value[split_model.FIELD], _MODEL_URL, MOST_MODEL_BYTES)
    else:
        problem = _file_problem(value)
    if problem:
        return problem
    if "sampler" in value:
        problem = sampler_problem(value["sampler"])
        if problem:
            return "model.%s" % problem
        if value["sampler"] != sampler:
            return "model.sampler is not the job's own sampler"
    return None


def _file_problem(value: Mapping[str, Any]) -> Optional[str]:
    """Why these are not the link, the SHA-256 and the size of a model in one file, or None."""
    if not isinstance(value["url"], str) or len(value["url"]) > 400 or not _MODEL_URL.fullmatch(value["url"]):
        return "model.url must be a Hugging Face link to one GGUF file at a fixed revision: https://huggingface.co/ORG/MODEL/resolve/<40-digit commit>/FILE.gguf"
    if _ONE_OF_SEVERAL.search(value["url"]):
        return "model.url names one part of a model that is split into several files. Such a model is named by all of them, in model.split_manifest"
    if not isinstance(value["sha256"], str) or not _SHA.fullmatch(value["sha256"]):
        return _WRONG_SHA
    if type(value["size_bytes"]) is not int or not 1 <= value["size_bytes"] <= MOST_MODEL_BYTES:
        return "model.size_bytes must be the file's size in bytes"
    return None


def reasoning_problem(job: Mapping[str, Any]) -> Optional[str]:
    """Why a job's `reasoning` is refused, or None. `asked` is `on`, for a template with a switch and no levels, or the highest of `levels`, which are all that the maker
    declares: the index asks every model at its highest, and a server shows a level by rendering another one otherwise. `source` is the page that says so, a citation that
    Runner does not open. The instruction is of one file under one version of an index, so the job has to name both by their digests. Whether Runner lists the file is asked
    when the job is run (`_reasoning_here`)."""
    said, model = job["reasoning"], job.get("model") or {}
    if not isinstance(said, dict) or set(said) != set(REASONING) or not isinstance(said["asked"], str) or not isinstance(said["levels"], list) or not isinstance(said["source"], str):
        return "reasoning must have exactly asked, levels and source"
    if not _definition(job["index"]).get("reasoning"):
        return "%s does not say how a model is asked to think, so a job for it has no reasoning" % job["index"]
    if "index_sha256" not in job:
        return "a job with reasoning must name the version of its index by index_sha256"
    if "sha256" not in model and split_model.FIELD not in model:
        return "a job with reasoning must name its model file by its SHA-256"
    if len(said["source"]) > 300 or not _SOURCE.fullmatch(said["source"]):
        return "reasoning.source must be a Hugging Face file link at a fixed revision"
    if said["levels"] != [level for level in LEVELS if level in said["levels"]]:
        return "reasoning.levels must be what the maker declares, each once and the lowest first, and allows only: %s" % ", ".join(LEVELS)
    if said["asked"] == batches.ON:
        return "reasoning.asked is either on, for the switch, or a level, and never both" if said["levels"] else None
    if said["asked"] not in LEVELS:
        return "reasoning.asked must be on or one of: %s" % ", ".join(LEVELS)
    if said["asked"] not in said["levels"][-1:]:
        return "reasoning.asked must be the highest of reasoning.levels, which is what the index asks at"
    return None


def without_a_maker_problem(job: Mapping[str, Any]) -> Optional[str]:
    """Why a job for the index of files without their maker's settings is refused, or None. Nothing is asked of a job for another index. That Runner does not list the file is asked when the
    job is run (`_run_here`), and that the file's header names these settings once it was fetched."""
    if not definition.without_a_maker(_definition(job["index"])):
        return None
    if "index_sha256" not in job:
        return "a job for %s must name its version by index_sha256" % job["index"]
    if file_settings.link_of(job.get("model") or {}) is None:
        return "a job for %s must name its model file by its link, and no setup and no built-in model" % job["index"]
    if file_settings.step_of(job["sampler"]) == file_settings.STEP and not file_settings.cited_from_itself(job["model"], job["sampler"]):
        return "a job for %s quotes its sampler from the header of its own model file, so sampler.source must be that file at the same commit" % job["index"]
    return None


def job_problem(job: Mapping[str, Any]) -> Optional[str]:
    """Why a capability-index job of the right shape is refused, or None. The Hub's rule, with this Runner's definitions."""
    if ("setup" in job) == ("model" in job):
        return "the job must name either a setup or a model"
    if job["protocol"] != PROTOCOL:
        return "the capability index runs under the reference_v1 protocol only"
    if job["tier"] not in known_tiers(job["index"]):
        return "this Runner does not know that index or tier"
    if "batch" in job and job["tier"] != definition.first_tier(_definition(job["index"])):
        return _batch_words(_definition(job["index"]))
    if "index_sha256" in job and not _SHA.fullmatch(job["index_sha256"]):
        return "index_sha256 must be the 64 hexadecimal digits of the definition file's SHA-256"
    return job_sampler_problem(job) or (model_problem(job["model"], job["sampler"]) if "model" in job else None) or (reasoning_problem(job) if "reasoning" in job else None) or (settings_problem(job, _definition(job["index"])) if "settings" in job else None) \
        or without_a_maker_problem(job)


# One changed setting ------------------------------------------------------------------------------

def limits_of_a_job(found: Mapping[str, Any], tier: str, batch: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """The reply limits that a job may set for this tier, or for what this batch of it asks: the least, the most, and the one that the index has itself (`not`).

    None where one number would be more than one change: where the tier does not ask every question once, because one limit would also end the asking again, and where
    the benchmarks do not all have the same limit, because it would lower some and raise others. A benchmark with a context of its own keeps it under every limit,
    so the limit has to leave room in it for the question."""
    if not definition.asks_once(found, tier):
        return None
    tiers = {name: one["panels"] for name, one in found["tiers"].items()}
    names = (batches.asked(tiers, batch, None, found.get("batches"))[0] if batch else None) or tiers[tier]  # a batch that there is not is refused elsewhere
    asked = [found["components"][name] for name in names]
    own = {one["reply_limit_tokens"] for one in asked}
    if len(own) != 1:
        return None
    return {"at_least": LEAST_REPLY, "at_most": min([MOST_REPLY, *(one["context_tokens"] - PROMPT_ROOM for one in asked if one.get("context_tokens"))]), "not": sorted(own)}


def settings_problem(job: Mapping[str, Any], found: Mapping[str, Any]) -> Optional[str]:
    """Why a job's `settings` are refused, or None. What depends on the model file is asked when the job is run (`_setting_here`), and stands in the offer."""
    settings = job["settings"]
    if not isinstance(settings, dict) or len(settings) != 1 or not set(settings) <= set(SETTINGS):
        return "settings must have exactly one of: %s" % ", ".join(SETTINGS)
    if "thinking" in settings:
        if settings["thinking"] != batches.OFF:
            return "settings.thinking can only be off"
        if not found.get("reasoning"):
            return "%s does not say how a model is asked to think, so a job cannot change it" % job["index"]
        if "sha256" not in job.get("model", {}):
            return "a job that turns thinking off must name its model file by model.sha256"
    else:
        allowed, limit = limits_of_a_job(found, job["tier"], job.get("batch")), settings["reply_limit"]
        if not definition.asks_once(found, job["tier"]):
            return "%s does not ask every question once with one reply limit, so a job cannot change it" % job["index"]
        if allowed is None:
            return "the benchmarks of this job do not all have the same reply limit in %s, so one number for all would be more than one change" % job["index"]
        if type(limit) is not int or not allowed["at_least"] <= limit <= allowed["at_most"]:
            return "settings.reply_limit must be a whole number of tokens from %d to %d" % (allowed["at_least"], allowed["at_most"])
        if limit in allowed["not"]:
            return "settings.reply_limit is the limit that the index has itself, so it would change nothing"
    if "slots" not in job:
        return "a job with settings must say in slots how many questions are asked at once"
    if job["limits"]["component_wall_seconds"] != COMPONENT_SECONDS:
        return "a job with settings keeps the index's own limit of %d seconds for a benchmark" % COMPONENT_SECONDS
    return None


def thinks_without(run: Any) -> List[str]:
    """The model files, by their SHA-256, that can be asked without thinking under the index that the run works by: those that Runner lists with a switch and that the
    run itself takes with `--thinking off`. Of any other file nobody knows it before its prompts are seen."""
    def can(model: Mapping[str, Any]) -> bool:
        try:
            return bool((model.get("reasoning") or {}).get("switch")) and run.asked_to_think(model, batches.OFF)["thinking"]["level"] == batches.OFF
        except run.IndexError_:
            return False
    return sorted({model["sha256"] for model in run.MODELS.values() if can(model)}) if run.DEFINITION.get("reasoning") and not definition.without_a_maker(run.DEFINITION) else []


def changes(run: Any, machine: Machine) -> Dict[str, Dict[str, Any]]:
    """What a job's `settings` may change here, by index: the reply limits for each tier, and the model files that can be asked without thinking. Nothing of an index
    that has neither."""
    told: Dict[str, Dict[str, Any]] = {}
    for name in definitions(run, machine):
        with contextlib.suppress(definition.DefinitionError, OSError, ValueError, KeyError, TypeError):  # gone since the worker was started: not offered
            found = run.DEFINITION if run.DEFINITION["index"] == name else definition.load(name)
            limits = {tier: limits_of_a_job(found, tier) for tier in found["tiers"]}
            with run.working_by(found) if found is not run.DEFINITION and found.get("reasoning") else contextlib.nullcontext():
                files_ = thinks_without(run) if found.get("reasoning") else []
            one = {**({"reply_limit": {tier: limit for tier, limit in limits.items() if limit}} if any(limits.values()) else {}), **({"thinking": {"off": files_}} if files_ else {})}
            told.update({name: one} if one else {})
    return told


def _setting_here(job: Mapping[str, Any], run: Any, sha256: Optional[str]) -> None:
    """Refuse a change that this Runner does not offer for this model file, before anything is fetched."""
    if "thinking" in job["settings"] and sha256 not in thinks_without(run):
        raise lane.HarnessError("this Runner does not know that thinking can be turned off for this model file")
    listed = run.listed_as({"sha256": sha256})
    if listed and listed["sampler"]["settings"] != job["sampler"]["settings"]:
        raise lane.HarnessError("the job's sampler is not the one that this Runner lists for its model file, so the job would change more than one setting")


# How the reference run asks a file ----------------------------------------------------------------

def reasoning_asks(run: Any, machine: Machine) -> Dict[str, Dict[str, List[str]]]:
    """What a job's `reasoning` can say here, by index: how the switch can stand and the words for a level. Empty where this worker fetches no model that a job names,
    or has no index that says how a model is asked to think."""
    return {name: {"switch": [batches.ON], "levels": list(LEVELS)} for name in (definitions(run, machine) if machine.model_fetch else ()) if _definition(name).get("reasoning")}


def _entry(job: Mapping[str, Any]) -> Dict[str, Any]:
    """A job's `reasoning` in the words of a listed model's entry."""
    return {"switch": True, "levels": list(job["reasoning"]["levels"]), "source": job["reasoning"]["source"]}


def _reasoning_here(job: Mapping[str, Any], run: Any, model: Mapping[str, Any]) -> None:
    """Refuse, before anything is fetched, what this Runner knows otherwise or could not show. Of a file that Runner lists its own entry is the one that says how it is
    asked, so the job has to say exactly that. Of any other file the job's word is taken, which a server cannot show for one level alone."""
    listed, said = run.listed_as(model), job["reasoning"]
    if listed:
        own = listed.get("reasoning") or {}
        level = run.asked_to_think({"label": listed["label"], "sha256": model.get("sha256"), "sampler": listed["sampler"], **({"reasoning": own} if own else {})}, None)["thinking"]["level"]
        if said != {"asked": level, "levels": own.get("levels"), "source": own.get("source")}:
            raise lane.HarnessError("this Runner lists the job's model file, and not with the reasoning that the job names")
    elif len(said["levels"]) == 1:
        raise lane.HarnessError("the job names one level of reasoning alone, and no server can show that its model took it")


# What a run was asked, held to its job ------------------------------------------------------------
# For a job with `settings`, with `reasoning` or with both. What is expected is taken from the job, the definition and Runner's own list, and never from what is looked at.

def _panels(job: Mapping[str, Any], run: Any) -> Dict[str, str]:
    """The benchmarks that this job asks, by its tier or its batch, each with its panel."""
    return dict(batches.asked(run.TIERS, job["batch"], None, run.DEFINITION.get("batches"))[0] if "batch" in job else run.TIERS[job["tier"]])


def _exactly(one: Any, other: Any) -> bool:
    """Whether two values of a JSON file are the same, in their types too: to Python 1 is equal to true."""
    return json.dumps(one, sort_keys=True) == json.dumps(other, sort_keys=True)


def _recorded(job: Mapping[str, Any], run: Any, model: Mapping[str, Any], folder: Path, answered: Iterable[str] = ()) -> bool:
    """Whether whatever was asked in this run's folder has its record there: of each benchmark of the job, at its own place, of its own panel and of the job's model file.

    The places are those of the job, and not the records that are found. A benchmark without a record is one that was never asked, unless its folder holds what only asking
    leaves, or the report has answers of it (`answered`).

    The lane writes one identity into the record and into its own report beside it, whether the benchmark was finished or not. So where that report is there, its identity is
    that of the record, whole and in its types, by the lane's own digest."""
    try:
        expected, runs, digest = _panels(job, run), folder / "runs", split_model.identity_of(model)
        for name in sorted({*expected, *answered, *(place.name for place in runs.glob("*") if place.is_dir())}):
            place = runs / name
            if not (place / "run.json").is_file():
                if name in answered or run.unclear(place):
                    return False
                continue
            identity = lane._load(place / "run.json")["identity"]
            if not isinstance(identity, dict) or identity["panel_id"] != expected[name] or digest is None or split_model.identity_of(identity["model"]) != digest:
                return False
            if (place / "report.json").is_file() and lane._digest(lane._load(place / "report.json")["identity"]) != lane._digest(identity):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _answered(report: Mapping[str, Any]) -> List[str]:
    """The benchmarks that a report has answers or a score of."""
    return [str(row.get("component")) for row in report["components"] if isinstance(row, dict) and (row.get("answered") or row.get("score") is not None)]


def _saved_setup(record: Path) -> Dict[str, Any]:
    """The setup that a run keeps in its folder, or nothing where that cannot be read."""
    try:
        return dict(lane._load(record)["setup"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _asked_model(job: Mapping[str, Any], run: Any, model: Mapping[str, Any]) -> Dict[str, Any]:
    """The run's own way of asking this very file (`model`, as the job or its setup names it): as a reference run does, by Runner's entry of it or by the job's `reasoning`,
    or without thinking where the job's `settings` say that. With `thinking`, as the run records it, and the sampler that goes with it."""
    listed = run.listed_as(model)
    known = {"reasoning": listed["reasoning"]} if "reasoning" in listed else {"reasoning": _entry(job)} if "reasoning" in job and not listed else {}
    return run.asked_to_think({"label": model["label"], "sha256": model.get("sha256"), "sampler": job["sampler"], **known}, batches.OFF if "thinking" in job.get("settings", {}) else None)


def _requests(job: Mapping[str, Any], run: Any, folder: Path) -> Dict[str, Dict[str, Any]]:
    """The identity of each benchmark's own request, as the lane keeps it. That one that was asked has one is `_recorded`'s to say."""
    places = {name: folder / "runs" / name / "run.json" for name in _panels(job, run)}
    return {name: lane._load(path)["identity"] for name, path in places.items() if path.is_file()}


_AS_IT_IS = {"level": None, "levels": None, "server": [], "sent": {"enable_thinking": True}}  # under an index that says nothing of how a model is asked to think


def _asks_to_think_so(request: Mapping[str, Any], thinking: Mapping[str, Any]) -> bool:
    """Whether a request asked as `thinking` says: the level that its server was started with, the levels that it was to be told from, and the switch."""
    off, levels = thinking["level"] == batches.OFF, thinking["levels"] or []
    return _exactly([request["server"].get(lane.EFFORT), request["server"].get(lane.LEVELS, []), request["generation"]["extra_body"]["chat_template_kwargs"], request.get(lane.THINKING)],
                    [thinking["level"] if thinking["server"] else None, levels if thinking["server"] or off else [], thinking["sent"], lane.OFF if off else None])


def _as_asked(job: Mapping[str, Any], run: Any, model: Mapping[str, Any], setup: Mapping[str, Any], folder: Path) -> bool:
    """Whether a run's setup is that of this job: its tier or batch, its model file (`model`, as the job or its setup names it), its one change and no other.

    A benchmark that the job asks is there, or the setup says why this machine left it out. The lane's own record of each benchmark that was asked has to show the same
    limit and the same way of thinking."""
    try:
        expected, left = _panels(job, run), setup.get("left_out") or {}
        here = {name: panel for name, panel in expected.items() if name in setup["panels"] or not left.get(name)}
        limit, off = job["settings"].get("reply_limit"), "thinking" in job["settings"]
        limits = {name: limit or run.COMPONENTS[name]["reply"] for name in here}
        listed = run.listed_as(model)
        asked = _asked_model(job, run, model)
        follows = evidence.off_sampler({**listed, "sampler": job["sampler"]}) if off else []
        given = {one["name"]: one for one in setup["overrides"]}
        requests, more = _requests(job, run, folder), () if listed else ("sampler", "thinking_levels") if "reasoning" in job else ("sampler",)
        return bool(
            here and setup["panels"] == here and not set(here) & set(left) and (setup["tier"], setup.get("batch")) == (job["tier"], job.get("batch"))
            and {name: setup["reply_limits"].get(name) for name in here} == limits and not set(setup.get("reply_ceilings") or {}) & set(here)
            and all(one["limits"]["output_tokens_per_item"] == limits[name] and _asks_to_think_so(one, asked["thinking"] if "thinking" in asked else _AS_IT_IS) for name, one in requests.items() if name in here)
            and (setup["slots"], setup["slots_given"]) == (job["slots"], True)
            and split_model.identity_of(model) is not None and split_model.identity_of(setup["model"]) == split_model.identity_of(model)
            and _exactly(setup.get("reasoning"), asked.get("thinking")) and setup["model"]["sampler"]["settings"] == asked["sampler"]["settings"]
            # A file that Runner does not list has its card's sampler among what was given, and the levels that its job names, in a reference run too.
            and len(given) == len(setup["overrides"]) and set(given) == {*job["settings"], *more}
            and (given["thinking"]["value"] == batches.OFF and (given["thinking"].get(evidence.FOLLOWS) or []) == follows if off else given["reply_limit"]["value"] == limits))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, run.IndexError_):
        return False


_SAVED = ("tier", "batch", "round", "panels", "left_out", "protocol", "definition", "seed", "hours", "slots", "slots_given", "at_once", "reply_limits", "reply_ceilings", "reasoning", "overrides", "model", file_settings.FIELD)


def _reasoned_as_asked(job: Mapping[str, Any], run: Any, model: Mapping[str, Any], setup: Mapping[str, Any], folder: Path) -> bool:
    """Whether the setup that a run saved in `folder` is one of this job's tier, index, file, sampler and reasoning, and every benchmark's own request was made with it.
    Where the job's `settings` turn thinking off, the run was asked without, and its setup still has the levels and the page of the reference."""
    try:
        said, listed, panels, asked = job["reasoning"], run.listed_as(model), _panels(job, run), _asked_model(job, run, model)
        reference = _asked_model({name: value for name, value in job.items() if name != "settings"}, run, model)["thinking"]
        by_the_job = [one["value"] for one in setup["overrides"] if one["name"] == "thinking_levels"]
        return bool(
            (setup["tier"], setup.get("batch")) == (job["tier"], job.get("batch")) and setup["panels"].items() <= panels.items()
            and setup["definition"] == {"index": job["index"], "sha256": job["index_sha256"]}
            and split_model.identity_of(model) is not None and split_model.identity_of(setup["model"]) == split_model.identity_of(model) and setup["model"]["sampler"] == asked["sampler"]
            and _exactly([reference["level"], reference["levels"], reference["source"]], [said["asked"], said["levels"], said["source"]]) and _exactly(setup["reasoning"], asked["thinking"])
            and _exactly(by_the_job, [] if listed else [{"levels": said["levels"], "source": said["source"]}])
            and all(_asks_to_think_so(one, asked["thinking"]) for one in _requests(job, run, folder).values()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, run.IndexError_):
        return False


def _held_to(job: Mapping[str, Any], run: Any, model: Mapping[str, Any], setup: Mapping[str, Any], folder: Path) -> bool:
    """Whether a run's saved setup and its requests are those of this job: of its changed setting, of its reasoning, or of both."""
    return ("settings" not in job or _as_asked(job, run, model, setup, folder)) and ("reasoning" not in job or _reasoned_as_asked(job, run, model, setup, folder))


def _reports_what_was_saved(run: Any, report: Mapping[str, Any], saved: Mapping[str, Any]) -> bool:
    """Whether a report agrees with the setup that the run saved in its folder, which `_held_to` has held to the job: the same values, and exactly one row for each
    benchmark of it, whether that brought a score or not. A partial run says so itself, and only a run in which every counted benchmark has its score is complete.
    A row with answers names the model file itself, by the digest of its kind. One without may name none, and never another."""
    try:
        setup, rows, kept, answered = report["setup"], report["components"], run.without_an_address(saved), _answered(report)
        digest, names = split_model.digest_field(saved["model"], "model_"), ("model_sha256", "model_split_manifest_sha256")
        return bool(
            all(_exactly(setup.get(name), kept.get(name)) for name in _SAVED)
            and len(rows) == len(kept["panels"]) and {row["component"]: row["panel"] for row in rows} == kept["panels"] and not (report.get("extension") or {}).get("components")
            and all({name: row[name] for name in names if name in row} in ((digest,) if row["component"] in answered else (digest, {})) for row in rows)
            and all(row["reply_limit"] == saved["reply_limits"][row["component"]] for row in rows if row.get("answered"))
            and (not report["index"].get("complete") or all(row["counted"] and row["state"] == "complete" for row in rows if not row["diagnostic"])))
    except (KeyError, TypeError, AttributeError):
        return False


# What this machine offers -------------------------------------------------------------------------

def setup_problem(setup: Mapping[str, Any]) -> Optional[str]:
    """Why a setup's `capability_index` entry is refused, or None. A setup without the entry never runs the index."""
    if SETUP_KEY not in setup:
        return None
    allowed = setup[SETUP_KEY]
    if not isinstance(allowed, dict) or set(allowed) - {"sampler"}:
        return "capability_index may hold a sampler and nothing else"
    if setup["server"].get("mode") != "managed":
        return "capability_index needs a model file, and this setup names a server that somebody else runs"
    return sampler_problem(allowed["sampler"]) if "sampler" in allowed else None


def not_carried() -> Optional[str]:
    """Why this copy of Runner cannot run the index as a job, or None.

    The run is part of the package. The definition, the panels of the tiers and the pins it reads are files beside the
    package, and a copy of Runner that was put together without them cannot run a job.
    """
    return NOT_CARRIED if files.missing(on_request=False, root=runner_root()) else None


def offer_problem(setups: Mapping[str, Mapping[str, Any]], machine: Machine = Machine()) -> Optional[str]:
    """Why a worker with these setups does not offer the capability index, or None. The run fetches its own server and takes none from a setup, so
    where the pinned build has none for this machine every job would fail."""
    return not_carried() or llama_cpp_builds.lacks() or (None if machine.model_fetch or any(SETUP_KEY in setup for setup in setups.values()) else NOT_ALLOWED)


def runnable(machine: Machine = Machine()) -> Dict[str, Dict[str, Any]]:
    """The indexes a job can name here without being a draft, each with its protocol and its tiers in the definition's order.

    That is the released index, whose file never changes, and the one beside it for model files without their maker's settings. That one is asked only of a file that a job names by
    its link, so a worker that fetches none does not offer it. No other, also where the definition file of an older one is still there, to read its
    runs with.
    """
    told: Dict[str, Dict[str, Any]] = {}
    for name in definition.frozen():
        try:
            found = lane._load(runner_root() / files.of(name))
            tiers = [str(tier) for tier in found["tiers"]]
            if tiers and (found["index"], found["protocol"]) == (name, PROTOCOL) and not _lacks(found) and (machine.model_fetch or not definition.without_a_maker(found)):
                told[name] = {"protocol": PROTOCOL, "tiers": tiers}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return told if definition.CURRENT in told else {}


def _lacks(found: Mapping[str, Any]) -> List[str]:
    """The panels of an index's tiers that this copy of Runner does not have. What an agent works on is no panel."""
    return sorted({panel for tier in found["tiers"].values() for name, panel in tier["panels"].items() if not found["components"][name].get("agent") and not batches.is_made(panel)})


def draft_problem(name: str) -> Optional[str]:
    """Why a worker cannot offer this draft, or None. For the person who names it when starting the worker."""
    if name not in definition.DRAFTS or name == definition.CURRENT:
        return "%s is no draft of this Runner. It has: %s" % (name, ", ".join(one for one in definition.DRAFTS if one != definition.CURRENT) or "none")
    try:
        found = definition.load(name)
    except (definition.DefinitionError, OSError, ValueError, KeyError, TypeError):
        return "this copy of Runner does not carry %s" % name
    lacks = _lacks(found)
    return "this copy of Runner lacks questions of %s: %s" % (name, ", ".join(lacks)) if lacks or found["protocol"] != PROTOCOL else None


def definitions(run: Any, machine: Machine) -> Dict[str, Dict[str, Any]]:
    """Every index that a job can name here, by name, as a claim says it: its version, whether it is the default or a draft, its tiers by the
    ids that a job names and the names that a person reads, and the tier that has batches. All of it is read from the definition.

    A sibling of `indexes`: a Hub from before this reads `indexes` alone, and so never hears of a draft."""
    told: Dict[str, Dict[str, Any]] = {}
    for name in (*(name for name in definition.frozen() if name == run.INDEX or name in runnable(machine)), *machine.drafts):
        try:
            found = run.DEFINITION if run.DEFINITION["index"] == name else definition.load(name)  # what the run has in memory is what it would ask
        except (definition.DefinitionError, OSError, ValueError, KeyError, TypeError):
            continue  # gone since the worker was started: not offered
        first = definition.first_tier(found)
        told[name] = {"sha256": found["sha256"], "protocol": found["protocol"], "state": found["state"], "default": name == definition.CURRENT, "draft": name in machine.drafts,
                      "tiers": [{"id": tier, **({"name": one["name"]} if one.get("name") else {})} for tier, one in found["tiers"].items()],
                      "first_tier": first, "batches": _most_batches({tier: one["panels"] for tier, one in found["tiers"].items()}, found)}
    return told


def definition_for(job: Mapping[str, Any], run: Any, machine: Machine) -> Mapping[str, Any]:
    """The definition that a job names, read once and checked, or a refusal. Fixed words, as for a built-in model that is another file.
    What is returned is what the run has to work by: a draft's file can change, so nothing after this may read it again.

    A job without `index_sha256`, from a Hub that does not send it, is held to the rule from before: an index whose file never changes, by its name."""
    named, wanted = job["index"], job.get("index_sha256")
    if named != run.INDEX and named not in definition.frozen():
        if named not in definition.DRAFTS:
            raise lane.HarnessError("this Runner's index run asks %s under %s, and no other index" % (run.INDEX, run.PROTOCOL))
        if named not in machine.drafts:  # given back, not failed: its owner can start the worker with it, and what was asked is kept
            raise lane.HarnessError("not started: this worker was not started with --offer-draft %s" % named)
        if wanted is None:  # a draft changes under one name
            raise lane.HarnessError("a job for a draft of the index must name its version, and this one does not")
    try:
        found = run.DEFINITION if named == run.INDEX else definition.load(named)
    except (definition.DefinitionError, OSError, ValueError, KeyError, TypeError):
        raise lane.HarnessError("this copy of Runner does not carry %s" % named) from None
    _hold_to(job, found)
    return found


def _hold_to(job: Mapping[str, Any], found: Mapping[str, Any]) -> None:
    if job.get("index_sha256") not in (None, found["sha256"]):
        raise lane.HarnessError("this Runner's %s is another version than the job names" % job["index"])


def most_batches(run: Any) -> int:
    """The highest batch of the first tier that this copy of Runner can ask. Some benchmarks have fewer than others."""
    return _most_batches(run.TIERS, run.DEFINITION)


def _most_batches(tiers: Mapping[str, Mapping[str, str]], found: Mapping[str, Any]) -> int:
    made = batches.plan(tiers, found.get("batches"))
    return max((number for name in tiers[definition.first_tier(found)] if name in made
                for number in range(1, len(made[name]["batches"]) + 1) if batches.is_made(batches.panel_of(made[name], number))), default=0)


def _free_bytes(folder: Path) -> Optional[int]:
    """Free disk where this folder is, or will be made."""
    try:
        return shutil.disk_usage(next(place for place in (folder, *folder.parents) if place.is_dir())).free
    except (OSError, StopIteration):
        return None


def cards_of_a_job() -> Optional[str]:
    """`cards` as a job that begins now would find it: by the owner's own CUDA_VISIBLE_DEVICES, or by the saved selection, which the worker puts there for a job."""
    policy = None if "CUDA_VISIBLE_DEVICES" in os.environ else cuda_device_policy.load_policy()
    return cards(",".join(device["uuid"] for device in policy["devices"])) if policy else cards()


def model_memory_bytes(run: Any) -> Optional[int]:
    """The memory that a model of this worker is loaded into, or None where this machine does not say.

    On a Mac it is what Metal lets a model use, and where that cannot be read the main memory. On NVIDIA cards it is the whole memory of the
    cards that a job would use (`cards_of_a_job`). Without a card it is the main memory.
    """
    with contextlib.suppress(lane.HarnessError, RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
        kind = run.accelerator()
        if kind == "cuda":
            sizes = {str(card.index): card.memory_mib for card in cuda_device_policy.inventory()}
            return sum(sizes[number] for number in run.card_list(cards_of_a_job()).split(",")) * 2**20
        memory = run.memory_gb()
        return (metal_memory.recommended_working_set() if kind == "metal" else None) or (None if memory is None else round(memory * 2**30))
    return None


_SEEN: Dict[Any, Dict[str, Any]] = {}  # by the function that looked: it starts several programs, and a worker asks the Hub every few seconds


def hardware(run: Any) -> Dict[str, Any]:
    """This machine as a report's `setup.machine` describes it, from the function that writes that, without Python's version and without what is not known.
    On NVIDIA cards also `cards`, the numbers of those that a job would use, as a report's `setup.cards` has them.

    It has no name of the machine or of a person, and no serial number. Which card or processor a benchmark's server used is read from that
    server's log, so a row's own `machine` cannot be said here.
    """
    with contextlib.suppress(RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):
        if run.machine not in _SEEN:
            seen = run.machine(run.accelerator())
            _SEEN[run.machine] = {name: value for name, value in seen.items() if name != "python" and value is not None}
        described = copy.deepcopy(_SEEN[run.machine])
        with contextlib.suppress(lane.HarnessError, RuntimeError, OSError, ValueError, KeyError, TypeError, AttributeError):  # a selection that names no card here
            if described and run.accelerator() == "cuda":
                described["cards"] = run.card_list(cards_of_a_job())
        return described
    return {}


def options(run: Any, machine: Machine, ready: bool) -> Dict[str, Any]:
    """What a job may ask of this worker beside an index, a tier and a setup, and what helps to choose a model for it.

    `ready` is for jobs that name their model what the claim's list `ready` is for setups: whether one could start now.
    `builtin_identity`: a job may name a built-in model's SHA-256 beside its name, and is refused here where that is another file.
    `split_models`: a job may name a model that is split into several files, by its `split_manifest`.
    `job_reasoning`: a job may say in `reasoning` how the reference run asks its file to think, in the words that `job_reasoning_asks` has for its index.
    `default_settings`: by index, the defaults of this machine's pinned server that a job's sampler may name, as it has to name them: the step S4, the build and the digest of their record.
    Without it no job with them fits.
    `settings`: what a job may change in its `settings`, by index (`changes`). Without it no job with `settings` fits, whether the claim is new or renews an earlier one.
    """
    described, changed, asks = hardware(run), changes(run, machine), reasoning_asks(run, machine)
    beside = [name for name in (definitions(run, machine) if machine.model_fetch else ()) if definition.without_a_maker(_definition(name))]
    own = sampler_defaults.offered(run.accelerator()) if beside else None
    memory, free, holds = run.memory_gb(), _free_bytes(machine.files) if machine.files else None, model_memory_bytes(run)
    return {"batch": most_batches(run), "slots": MOST_AT_ONCE, "model_fetch": machine.model_fetch, "ready": bool(machine.model_fetch and ready),
            "builtin_identity": True, "split_models": True, "builtin_models": {name: {"label": model["label"], "sha256": model["sha256"], "size_bytes": model["bytes"], "sampler": model["sampler"]}
                               for name, model in sorted(run.MODELS.items())},
            **({} if free is None else {"free_disk_bytes": free}), **({} if memory is None else {"memory_bytes": round(memory * 2**30)}),
            **({} if holds is None else {"model_memory_bytes": holds}), **({"machine": described} if described else {}), **({"settings": changed} if changed else {}),
            **({"job_reasoning": True, "job_reasoning_asks": asks} if asks else {}), **({"default_settings": {name: dict(own) for name in beside}} if own else {})}


def offer(types: Iterable[str], setups: Mapping[str, Mapping[str, Any]], machine: Machine = Machine(), ready: bool = False) -> Dict[str, Any]:
    """What a claim tells the Hub beside the job type's name, as the claim's `capability_index`. Nothing where the type is not offered.

    The Hub's queue knows a job by its type and its setup's name. With this it also knows which index and tiers this
    Runner runs, which of the offered setups allow the index, and the sampler a setup names as the only one, so it can
    keep a job that would fail here. A setup's entry is its `capability_index` from the setup file, as it is there.

    `report_format` is the name of the format this Runner's run writes its report in. A Hub that cannot read that format
    can keep the job, where otherwise the run would take its hours and the report be refused when it is sent. A run
    that cannot be loaded writes no report: then no index is named, and no job fits.

    `definitions` names every index with its version, drafts too where the worker was started with one. A claim that has it takes a job
    with `index_sha256`, and refuses one whose version is another. `indexes` has those of them that are no draft.

    `options` says which of the newer fields of a job this worker takes. A Runner from before them sends none, and a Hub
    must hand it no job that has one: it would refuse the job as one outside its vocabulary.
    """
    if JOB_TYPE not in types:
        return {}
    allowed = {name: dict(setup[SETUP_KEY]) for name, setup in sorted(setups.items()) if SETUP_KEY in setup}
    try:
        run = index_run()
        return {"capability_index": {"report_format": str(run.VERSION), "indexes": runnable(machine), "setups": allowed, "options": options(run, machine, ready),
                                     "definitions": definitions(run, machine)}}
    except lane.HarnessError:
        return {"capability_index": {"indexes": {}, "setups": allowed}}


# One job ------------------------------------------------------------------------------------------

def index_run() -> Any:
    """The index run's module. Loaded here and not with this package's command line: it reads its definition when it is imported."""
    if not_carried():
        raise lane.HarnessError(NOT_CARRIED)
    try:
        return importlib.import_module(__package__ + ".capability_index")
    except Exception as error:  # a definition file that does not hang together, or a file that is being edited
        raise lane.HarnessError("the capability index run could not be loaded: %s" % error) from None


def hours_of(seconds: int) -> float:
    """`--hours` for this many seconds. The run cuts hours * 3600 down to whole seconds, which for about one
    value in twenty would be a second less. Those get half a second more, and the Hub allows a second of difference."""
    hours = seconds / 3600
    return hours if int(hours * 3600) == seconds else (seconds + 0.5) / 3600


def cards(visible: Optional[str] = None) -> Optional[str]:
    """The NVIDIA cards this job may use, as nvidia-smi numbers them, for `--cards`. None on a machine without any.

    The worker has put its saved selection into CUDA_VISIBLE_DEVICES, or left the owner's own value there. The index run
    sets that variable itself for every benchmark, from `--cards`, so the choice is handed over in its words: with a
    selection those cards, without one all cards. A report names cards by number. Their UUIDs stay here. `visible` stands for that variable's value.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    try:
        found = sorted(cuda_device_policy.inventory(), key=lambda card: card.index)
    except RuntimeError:
        found = []
    if visible is None:
        return ",".join(str(card.index) for card in found) or None
    names = [name.strip() for name in visible.split(",") if name.strip()]
    if names and all(name.isdigit() for name in names):
        return ",".join(names)
    if not names and not found:
        return None  # nothing to hide here
    by_uuid = {card.uuid: str(card.index) for card in found}
    chosen = [by_uuid.get("GPU-" + name[4:].lower()) for name in names]
    if not chosen or None in chosen:
        raise lane.HarnessError("the capability index needs CUDA_VISIBLE_DEVICES to name at least one card, by its number or its full UUID")
    return ",".join(chosen)


def files_folder(state: Path, machine: Machine) -> Path:
    """Where the run keeps what it fetches, once for all jobs of this worker."""
    return machine.files or state / FILES


def arguments(job: Mapping[str, Any], setup: Mapping[str, Any], folder: Path, chosen_cards: Optional[str], machine: Machine = Machine()) -> Tuple[List[str], Dict[str, Any]]:
    """The index run's command line for this job, and the model file it names: the setup's model with the job's sampler.

    The run's folder is `index` in the job's folder, so a second claim of the same job continues it. The server, the
    customer model and anything else the run fetches go to one folder for all jobs. Of the setup's server nothing is
    used: the run starts the llama-server that the index pins, with the context each benchmark needs. For a job that
    names its model, `setup` is what `fetched_setup` made of it.
    """
    model = {**setup["model"], "sampler": job["sampler"]}
    # A job holds the tier's id. The line says it in the one form that can mean no other tier: in every candidate that is --tier and the id.
    words = ["run", "--model", str(folder / "index-model.json"), *definition.tier_arguments(index_run().DEFINITION, job["tier"]), "--hours", repr(hours_of(job["limits"]["component_wall_seconds"])),
             "--unattended", "--output", str(folder / "index"), "--files", str(files_folder(folder.parent, machine))]
    for option in ("batch", "slots"):
        words += ["--" + option, str(job[option])] if option in job else []
    for name, value in job.get("settings", {}).items():  # one number for all becomes the limit of each benchmark that is asked
        words += ["--thinking", value] if name == "thinking" else [word for component in _panels(job, index_run()) for word in ("--reply-limit", "%s=%d" % (component, value))]
    if "reasoning" in job and not index_run().listed_as(model):  # a listed file is asked as its entry says, which is what the job says too
        words += ["--thinking-levels", ",".join(job["reasoning"]["levels"]) or batches.ON, "--thinking-source", job["reasoning"]["source"]]
    # A job names its index. The line does too where that index goes on from another one: there a tier's word alone can be refused as unclear.
    words += ["--index", index_run().INDEX] if index_run().DEFINITION.get("succeeds") else []
    return words + (["--cards", chosen_cards] if chosen_cards else []), model


def fetched_setup(job: Mapping[str, Any], index: Any, place: Path) -> Dict[str, Any]:
    """The model that a job names, in the words of the run's own model file: a link, its size and SHA-256, and the file's name in `place`.

    The run fetches it and checks it by its SHA-256, or finds it there already. A file that is there under another name is
    used as it is. A linked file gets part of its SHA-256 into its name, because many repositories name their files alike. The run
    decides the name again when it has the folder's lock, by the same rule (`pinned_files`), and writes over no other file.
    The files of a split model keep their names, in a folder of their own (`split_model.first_file`).
    """
    named = job["model"]

    if split_model.FIELD in named:
        manifest = named[split_model.FIELD]
        model = {"label": named["label"], split_model.FIELD: manifest, "bytes": manifest["size_bytes"], "file": split_model.first_file(manifest)}
        free, there = _free_bytes(place), 0
        for path, part in zip(split_model.beside(place / model["file"], len(manifest["parts"])), manifest["parts"]):  # by their sizes: the run checks what they are
            there += next((min(one.stat().st_size, part["size_bytes"]) for one in (path, pinned_files.partial_of(path, part["sha256"])) if one.is_file()), 0)
        if free is not None and free < model["bytes"] - there:
            raise lane.HarnessError("there is not enough free disk for the model file")
        return {"model": model}
    if "builtin" in named:
        if named["builtin"] not in index.MODELS:
            raise lane.HarnessError("this Runner has no built-in model with that name")
        model = dict(index.MODELS[named["builtin"]])
        if named.get("sha256", model["sha256"]) != model["sha256"]:  # two versions of Runner can know one name with two files
            raise lane.HarnessError("this Runner's built-in model %s is another file than the job names" % named["builtin"])
        if model.pop("sampler") != job["sampler"]:
            raise lane.HarnessError("the job's sampler is not the one this Runner's built-in model names")
    else:
        model = {"label": named["label"], "url": named["url"], "sha256": named["sha256"], "bytes": named["size_bytes"]}
        model["file"] = "%s-%s.gguf" % (named["url"].rsplit("/", 1)[1][:-len(".gguf")][:150], model["sha256"][:12])
    own = place / model["file"]
    here = next((path for path in (own, *sorted(place.glob("*.gguf"))) if pinned_files.is_this_file(path, model["sha256"], model["bytes"])), None)
    if here:
        model["file"] = here.name
        return {"model": model}
    target, _there = pinned_files.place_for(own, model["sha256"], model["bytes"])
    if target is None:
        raise lane.HarnessError("other files have every name that the model file could get")
    model["file"] = target.name
    begun, free = pinned_files.partial_of(target, model["sha256"]), _free_bytes(place)  # the run continues what was begun
    if free is not None and free < model["bytes"] - (begun.stat().st_size if begun.is_file() else 0):
        raise lane.HarnessError("there is not enough free disk for the model file")
    return {"model": model}


class _Lines(io.TextIOBase):
    """What the index run prints, handed on line by line. `refusal` keeps the sentence its command line ended with,
    and `heard` whether a line began with `listen_for`."""

    def __init__(self, say: Callable[[str], None], refusals: bool = False, listen_for: Optional[str] = None) -> None:
        self.say, self.refusals, self.rest, self.refusal, self.listen_for, self.heard = say, refusals, "", None, listen_for, False
        self.streams = (sys.stdout, sys.stderr)  # `say` may print, and must not print into this

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            self.line(line)
        return len(text)

    def line(self, text: str) -> None:
        if self.refusals and text.startswith(_REFUSAL):
            self.refusal = text[len(_REFUSAL):]
        self.heard = self.heard or bool(self.listen_for and text.startswith(self.listen_for))
        with contextlib.redirect_stdout(self.streams[0]), contextlib.redirect_stderr(self.streams[1]):
            self.say(text)

    def end(self) -> None:
        if self.rest:
            self.line(self.rest)
        self.rest = ""


class OutOfRoom(lane.HarnessError):
    """The run stopped for want of something that can come back, and the same job continues in its folder: the memory estimate had no room for
    the next start, or the folder for models is gone.
    `asked`: whether this attempt counts as one. It does not where it asked nothing and only found that there is still no room."""

    def __init__(self, words: str, asked: bool) -> None:
        super().__init__(words)
        self.asked = asked


def _attempts(runs: Path) -> int:
    """How often a benchmark was asked in this folder. A record that cannot be read counts as none."""
    count = 0
    for path in runs.glob("**/run.json"):
        with contextlib.suppress(OSError, ValueError, AttributeError, TypeError):
            count += len(lane._load(path).get("attempts") or [])
    return count


STOPPED = "stopped.json"  # in the job's folder: why its last attempt here started nothing more, for whoever takes the job up again


def earlier_ending(folder: Path) -> Optional[str]:
    """For the line that says that a job is taken up again: what memory had to do with how it ended here before. One of four, which are four events: it was
    not attempted; it had begun and nothing more was started; it was not known whether there was room; or the memory guard ended a benchmark while it was being asked. None where it was none of them."""
    for name in ("failed.json", STOPPED):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError, lane.HarnessError):
            reason = lane._load(folder / name)["reason"]
            if reason.startswith((index_run().OVER_BUDGET, index_run().STOPPED_OVER_BUDGET, index_run().UNAVAILABLE)):
                return reason
    for path in sorted((folder / "index" / "runs").glob("*/report.json")):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError, lane.HarnessError):
            index, guard = index_run(), "memory_pressure_critical"
            if index.last_outcome(lane._load(path)) == guard:
                return "%s %s" % (index.COMPONENTS[path.parent.name]["name"], index.ENDINGS[guard])
    return None


class Progress:
    """How far an index run is, taken from the lines it prints and passed on as they are. `now` goes with the heartbeats.

    A benchmark that asks again what ran out of room begins a new count, of the questions that it asks again. Then `now` also says which asking
    it is and under which limit: the lane says when one begins, and the limits are those in its own record of the benchmark, in `runs`.
    Before the first benchmark `now` is a stage: `preparing`, or what is being fetched and how much of it is there (`fetching`).
    So it is while a run looks at the memory and measures how many questions at once are fastest: that comes before a benchmark's first question,
    takes minutes, and is no part of the benchmark's own time, by which a Hub says how long a run has left.
    """
    _BENCHMARK = re.compile(r"\[(\d+) of (\d+)\] (.+), ([a-z0-9][a-z0-9._-]*)")
    _ANSWERED = re.compile(r"\s*(\d+) of (\d+) items answered")
    _SETTING_UP = re.compile(r"\s*(?:looking at the free memory (?:for \d+ seconds|again).*|measuring how many at once this server writes fastest: .*|waiting, at most \d+ minutes: it was begun with .*)")
    _LIMIT = re.compile(r"\s*reply limit (\d+): (\d+) of \d+ items(?:, \d+ at once)?")

    def __init__(self, say: Callable[[str], None], runs: Optional[Path] = None) -> None:
        self.say, self.runs = say, runs
        self.aside: Optional[Dict[str, Any]] = None  # the benchmark that a run sets itself up for
        self.now: Optional[Dict[str, Any]] = {"stage": "preparing"}

    def fetching(self, stage: Optional[str], there: int, whole: int) -> None:
        """What `capability_index.watched` calls. Everything is fetched before the first question, and between two downloads the run prepares."""
        self.now = {"stage": stage, "bytes": there, "of_bytes": whole} if stage else {"stage": "preparing"}

    def __call__(self, line: str) -> None:
        with contextlib.suppress(lane.HarnessError, OSError, ValueError, KeyError, TypeError, AttributeError):  # a count is never worth a run
            self._hear(line)
        self.say(line)

    def _hear(self, line: str) -> None:
        if self._SETTING_UP.fullmatch(line):
            if self.now and "component" in self.now:
                self.aside, self.now = self.now, {"stage": "preparing"}
            return
        if self.aside and (line.strip() == "loading the model" or self._ANSWERED.fullmatch(line) or self._LIMIT.fullmatch(line)):
            self.now = self.aside
        if self.aside and self.now is self.aside or line.startswith("["):
            self.aside = None
        begins, answered, limit = self._BENCHMARK.fullmatch(line), self._ANSWERED.fullmatch(line), self._LIMIT.fullmatch(line)
        if begins:
            self.now = None  # the last benchmark's numbers are not this one's
            component = {spec["name"]: key for key, spec in index_run().COMPONENTS.items()}[begins.group(3)]
            self.now = {"component": component, "answered": 0, "of": len(lane.load_panel(begins.group(4))["item_ids"]),
                        "done": int(begins.group(1)) - 1, "components": int(begins.group(2))}
        elif limit and self.now:
            plain = {name: self.now[name] for name in ("component", "done", "components")}
            self.now = {**plain, "answered": 0, "of": int(limit.group(2)), **self._asking(plain["component"], int(limit.group(1)))}
        elif answered and self.now:
            self.now = {**self.now, "answered": int(answered.group(1)), "of": int(answered.group(2))}

    def _asking(self, component: str, limit: int) -> Dict[str, int]:
        """Which asking of this benchmark this limit is, from the second on. Nothing for the first, and where the lane's record does not say it."""
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            limits = lane._load(self.runs / component / "run.json")["identity"][lane.ESCALATION]["limits"] if self.runs else []
            place = limits.index(limit)
            if place:
                return {"asking": place + 1, "reply_limit": limit, "cut_off_at": limits[place - 1]}
        return {}


def _fixed(sentence: str, otherwise: str, known: Iterable[Tuple[str, str]] = ()) -> str:
    return next((words for part, words in (*known, *_KNOWN) if part in sentence), otherwise)


# What leaves this machine --------------------------------------------------------------------------
# A report has three kinds of text. What a program compares or a reader looks up (`_FIELDS`) is sent as it is or not at all: nothing in it is ever
# rewritten, whatever this machine's user is called. A reason that another program gave (`_REASONS`, and every field that is not known here) is
# sent whole, or its place is taken by a fixed sentence. Runner's own sentences (`_OWN_SENTENCES`) quote such reasons, and quote what was sent.
# A field that is not known here can hold one of Runner's own words all the same. Such a value is sent as it is where the value itself proves that
# (`_proven`), and the field's name never does. Two places hold another program's words under a name that says otherwise, and are held to what Runner
# itself writes there: why a measurement was not made (`_MEASUREMENT_REASON`), and which Python was given by hand (`_python_override`).
LEFT_OUT = "a local detail was left out here, and the sentence with it"
# In the place of why a measurement was not made, where that is not one of the measurement's own sentences (`_MEASUREMENT_REASON`).
MEASUREMENT_FAILED = "the measurement failed, and what it said stays on the machine that ran it"
_FIELDS = frozenset("""index tier protocol version written commit runtime component components components_counted components_missing diagnostics category name label file
    model_file panel panels harness benchmark unit floor_is regraded_by source repository revision provider accelerator system machine os chip python driver_version cards
    processor tier_also_has tier_leaves_out projection_lacks interval_from scoring_version items regrade_once_differed
    level levels value build k v clock chains against kind passed_by_question passed_by_question_because""".split())
_CODES = frozenset("""state outcome known_from ran_on because counts_as sandbox model_code thinking sent resolves_to chosen_by measured_by stopped_by re_asks re_asks_why
    re_asks_checked reason caveat says_below""".split())  # one word of a program's. More than one word is a reason
# A split manifest's format is sent as it is where it is this one word, and at no other place and in no other wording: any other text is no field.
_MANIFEST_FORMAT = "%s.format" % split_model.FIELD
_REASONS = frozenset(("problem", "regrade", "regrade_problem", "left_out"))
_OWN_SENTENCES = frozenset("""why_not_counted words remarks read_before not_measured not_in_this_run beside holds unfinished diagnostics_unfinished cut_off_much thinking_much
    why_diagnostic why_from_there closed_points open_points question what outcome_in_words other_versions no_reached_an_answer_because reached_an_answer_means
    re_asks_in_words""".split())
_BY_COMPONENT = frozenset(("panels", "left_out", "not_in_this_run", "projection_lacks"))  # what is below them has a benchmark's or a tier's name, and is of their kind
# Reasons that Runner itself gives, whole. They stay also where the user of this machine is called "memory" or "docker".
_OWN_REASONS = re.compile("|".join((
    r"matches|differs|contradicted|of another run|graded once", r"Docker is not running here", r"it needs Linux on x86_64 with Docker, and this machine is another",
    r"no room for the customer model: this machine has \d+ GB of memory, and the customer model beside this model(?: and another run's customer)? needs about \d+ GB",
    r"gave up after \d+ minutes: (?:another local model server or benchmark is running|memory pressure is elevated or unknown \(level \w+\)|Another public benchmark run is active\."
    r"|Another harness preparation is running\.)", r"its saved run did not test the model's programs in a sandbox, and the index counts no other",
    r"the report's replies do not add up to its score", r"the server exited while loading the model", re.escape(MEASUREMENT_FAILED))))
# How a reason begins that Runner put before another program's words. That beginning is kept.
_BEGINNING = re.compile(r"(?:could not be prepared|failed|no sandbox for the model's programs|no room for the customer model|gave up after \d{1,5} minutes): ")
# What a reason with a local detail in it is about, by a part of it, and the words that are sent in its place. The first that fits.
_ABOUT = (*_KNOWN,
          ("it is not known whether questions were asked", "it is not known whether questions were asked in its folder, so nothing there was changed"),
          ("No space left on device", "there was no room left on the disk"), ("not enough free disk", "there was no room left on the disk"),
          ("Permission denied", "this machine refused access to something that it needs"), ("Operation not permitted", "this machine refused access to something that it needs"),
          ("Name or service not known", "the network could not be reached"), ("nodename nor servname", "the network could not be reached"),
          ("Temporary failure in name resolution", "the network could not be reached"), ("Network is unreachable", "the network could not be reached"),
          ("No such file or directory", "something that it needs is not there"), ("returned non-zero exit status", "a program that it started ended with an error"))
_REPOSITORY = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", re.ASCII)
_LINK = re.compile(r"https?://[^\s'\"<>()\[\]|]+", re.IGNORECASE)
_PUBLIC_LINK = re.compile(r"https://(?:[a-z0-9-]+\.)+(?!local\b|lan\b|home\b|internal\b)[a-z]{2,24}(?:/[\w./+:@=-]*)?", re.IGNORECASE | re.ASCII)
_NO_PATH = re.compile(r"(?<![\w/\\.~-])(?:\d+(?:\.\d+)?/\d+(?:\.\d+)?|and/or|n/a|tok/s|w/|runs/|\w+/PCIe(?:/SSE2)?)(?![\w/\\])")
# Any slash, a drive letter, a home folder by a tilde, an account at a machine, and a machine on a local network.
_PLACE = re.compile(r"[/\\\u2044\u2215\u29f8\uff0f\uff3c]|(?<![\w.])~(?=[^\W\d])|(?<![^\W\d_])[A-Za-z]:(?=[^\W\d])|[^\W\d][\w.-]{0,64}@[\w-]|[\w-]\.(?:local|lan|internal)\b", re.IGNORECASE)
_ACCOUNT = re.compile(r"[/\\](?:Users|home)[/\\]+([^/\\'\"\n]+)", re.IGNORECASE)


# What a value itself proves to be Runner's own ------------------------------------------------------
# A field that is in none of the lists above is a reason, whatever it holds, and a reason goes whole when a word in it is what this machine's user is called. Many
# such fields hold one of Runner's own words: a level of reasoning, a panel, a benchmark, the time of a measurement. A user called `high`, `pro` or `2026` must not
# take those out of a report, and with them what a Hub compares. So a value there is sent as it is where the value proves that it is Runner's: it is one of the words
# that Runner's code, its definitions or its panels have for that very place, or it has the one form that Runner writes in that very place, a time of a measurement
# or a card's memory (`_own_words`). A place lets nothing through by itself: any other text in it is a reason as before. And no form proves anything anywhere else:
# a number or a time in a reason, or in a field that nobody knows, is another program's text like any other, and goes with the user's name in it.
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")  # as the run writes the time of a measurement
_WHOLE_MIB = re.compile(r"[0-9]{1,9}")  # as nvidia-smi says a card's memory, which the run keeps as text
_ROWS = (("components",), ("extension", "components"))  # where a report has the rows of its benchmarks
_CHOSEN = ((), ("escalation", "rungs"))  # where a row has an `at_once_chosen`: its own, and each later reply limit's
_ANY = "*"  # in a place: any one name, such as a benchmark's
REASONING_EFFORT = "--reasoning-effort"  # the run's own word in `reasoning.server`, before the level
UNKNOWN_NAMES = ("refused", "the_default", "a_prompt_of_its_own")  # the lane's three answers to what a chat template makes of a level's name that no template has
# Why a measurement of how many at once is fastest was not made stands in a row, at `at_once_chosen.measurement.not_measured`. The index's own summary has the
# same name, `index.not_measured`, and is a list of Runner's sentences. The one in a row is mostly what the lane or the lock said when the measurement broke
# off: another program's words. So it is told from the summary by where it stands, these three names at the end of its place. And it is not read for a name, as
# a reason is: a folder can be delivered from another machine or account than the one that made it, whose names nobody here knows. It is sent only where it is
# one of the sentences that the measurement itself writes (`_said_of_a_measurement`), whatever the user is called. In the place of anything else stands
# MEASUREMENT_FAILED. What the error said stays in the folder, which is not changed.
_MEASUREMENT_REASON = ("at_once_chosen", "measurement", "not_measured")
NOTHING_TO_CHOOSE = "memory allows one at a time, so there is nothing to choose"
NOT_SETTLED = "the readings did not settle on one number in %d s: %s (tokens a second %s)"
COULD_NOT_BE_MADE = "the measurement could not be made (%s)"
_busy_words = lane.readiness_problem  # the lane's own sentences for a machine that is busy, by the function that writes them


def _is_a_time(text: str) -> bool:
    """Whether this is a time as the run writes one, and a time that there is: `2026-99-99T99:99:99Z` is none."""
    if not _TIME.fullmatch(text):
        return False
    try:
        datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True


def _errors() -> FrozenSet[str]:
    """The names of the kinds of error that a measurement gives up on: those that Python and its libraries have loaded."""
    import urllib.error
    found, todo = set(), [OSError, ValueError, urllib.error.URLError]
    while todo:
        kind = todo.pop()
        if kind.__name__ not in found:
            found.add(kind.__name__)
            todo += kind.__subclasses__()
    return frozenset(found)


def _said_of_a_measurement(text: str) -> bool:
    """Whether this is one of the sentences that the measurement of how many at once is fastest writes itself where it was not made: the fixed ones, the lane's
    two for a machine that is busy as the lane's own function writes them, the lock's, and the one that names the kind of an error. Not what an error said."""
    from . import capability_index_at_once as at_once
    try:
        locked = tuple(getattr(index_run(), "LOCKED", ()))
    except lane.HarnessError:
        locked = ()
    if text in (NOTHING_TO_CHOOSE, MEASUREMENT_FAILED, at_once.NOT_ON_THIS_BACKEND, _busy_words({}, True), *locked):
        return True
    level = re.fullmatch(r"[^()]{1,80} \(level ([0-9]{1,3}|None)\)", text)  # macOS's number for its memory pressure, or none where nobody could read it
    if level and text == _busy_words({"system": "Darwin", "pressure_level": level.group(1)}, False):
        return True
    kind = re.fullmatch(re.escape(COULD_NOT_BE_MADE).replace("%s", "([A-Za-z_][A-Za-z0-9_]{0,60})"), text)
    if kind and kind.group(1) in _errors():
        return True
    before, after = NOT_SETTLED.split("%s", 1)  # around the readings, which are said as `4 at once 277, 8 at once 421`
    reading = "[0-9]{1,6} at once [0-9]{1,7}"
    return bool(re.fullmatch(re.escape(before).replace("%d", "[0-9]{1,6}") + "%s(?:, %s)*" % (reading, reading) + re.escape(after % at_once.RANKS_ONLY), text))


@functools.lru_cache(maxsize=8)
def _carried(definitions: Path, resources: Path) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """The benchmarks that the index definitions of this Runner name, and the panels that its lane can ask: the names that stand in those files, read once.
    A panel is a file of the lane's panels, or a set of agent tasks with what a run may name of it: `all`, one of its samples or one task.
    A name is never looked up by a text of a report, so no text decides which file is opened."""
    components: set = set()
    with contextlib.suppress(OSError):
        for path in sorted(definitions.glob("capability-index-*.json")):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                components |= {name for name in lane._load(path)["components"] if isinstance(name, str)}
    panels: set = set()
    with contextlib.suppress(OSError):
        panels = {path.name[:-len(".json")] for path in (resources / "panels").glob("*.json")}
    with contextlib.suppress(OSError):
        for path in sorted((resources / "agent_tasks").glob("*.json")):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                held = lane._load(path)
                names = ["all", *(name for name in held if re.fullmatch(r"sample_\d+", name)), *(task["name"] for task in held["tasks"])]
                panels |= {"%s:%s" % (held["benchmark"], name) for name in names if isinstance(held["benchmark"], str) and isinstance(name, str)}
    return frozenset(components), frozenset(panels)


def _said_of_conversations(text: str) -> bool:
    """Whether this is the lane's own sentence about tau2's conversations that count as not passed. It holds numbers, so it is no member of a list: it is
    Runner's where the lane's own function writes exactly this text from the numbers in it."""
    from . import public_harness_tau2 as tau2
    numbers = [int(number) for number in re.findall(r"\d{1,9}", text, re.ASCII)]
    with contextlib.suppress(Exception):  # whatever the function makes of numbers that are no counts: then the text is not proven
        if not numbers:
            return text == tau2._in_words(0, 0, {}, 0)
        parts = len(numbers) - 5  # the conversations, then one number for each part that is said, then the score in two numbers and the other score in two
        for said in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
            if len(said) == parts:
                counts = [0, 0, 0]
                for place, number in zip(said, numbers[1:]):
                    counts[place] = number
                if text == tau2._in_words(numbers[0], numbers[1 + parts], {"agent": counts[0], "customer": counts[1]}, counts[2]):
                    return True
    return False


def _own_words() -> Dict[Tuple[str, ...], Any]:
    """For each place of a report that is in none of the lists of fields and holds one of Runner's own words: those words, or a rule for them. A place is the
    names that lead to it from the top of a report, a list counting for nothing, and `_ANY` for one name.

    Every word is taken from where Runner has it: a level of reasoning from the lane's usual names and the models that the run lists, a benchmark from the
    definitions, a panel from the lane's panel files, and the rest from the constants of the code that writes the field. Two stand in that code without a
    name (`REASONING_EFFORT`, `UNKNOWN_NAMES`); a test holds them to what the code writes. Where the index run cannot be loaded there is no report, and its
    words are left out here: then such a field is a reason, as it was. What an override was set to, where that is one text, is no part of this: `value` is
    a field that is sent as it is."""
    from . import capability_index_at_once as at_once, public_harness_escalate as escalate
    try:
        run = index_run()
    except lane.HarnessError:
        run = None
    components, panels = _carried(definition.FOLDER, lane._resources())
    listed = getattr(run, "MODELS", None) or {}
    levels = frozenset(lane.USUAL_LEVELS) | {level for model in listed.values() for level in (model.get("reasoning") or {}).get("levels") or () if isinstance(level, str)}
    highest = frozenset(filter(None, [getattr(run, "HIGHEST", None)]))
    locator = frozenset(value for value in (getattr(run, "NOT_PUBLIC", None) or {}).values() if isinstance(value, str))
    template = {("names",): frozenset(lane.USUAL_LEVELS), ("rendered_like",): frozenset(lane.USUAL_LEVELS), ("unknown_name",): frozenset(UNKNOWN_NAMES)}
    chosen = {("memory", "decided_by"): frozenset((escalate.BEFORE_THE_LOAD, escalate.AFTER_THE_LOAD)),
              ("measured_at",): _is_a_time, ("measurement", "measured"): _is_a_time, ("measurement", "not_measured"): _said_of_a_measurement,
              ("measurement", "readings_are"): frozenset((at_once.RANKS_ONLY,)), ("measurement", "texts"): frozenset((at_once.SETTINGS["texts"],)),
              ("measurement", "sampler", "samplers"): frozenset(at_once.SAMPLER["samplers"])}
    row = {("batch", "whole"): panels, (_queue_field(), "asked_with"): panels,
           ("escalation", "re_asks_expected"): frozenset((escalate.CONTINUED, escalate.ASKED_AGAIN)), ("escalation", "re_asks_why"): frozenset(escalate.WHY.values()),
           ("conversations", "counted_as_not_passed", "in_words"): _said_of_conversations,
           **{("server", "reasoning", "template", *place): words for place, words in template.items()},
           **{(*before, "at_once_chosen", *place): words for before in _CHOSEN for place, words in chosen.items()}}
    return {
        ("setup", "reasoning", "asked"): levels | highest | {batches.OFF},
        ("setup", "reasoning", "server"): levels | {REASONING_EFFORT},
        ("setup", file_settings.FIELD, "rule"): frozenset((file_settings.RULE,)), ("setup", file_settings.FIELD, "step"): frozenset((file_settings.STEP, sampler_defaults.STEP)),
        ("setup", file_settings.FIELD, "marks"): frozenset((file_settings.MARK, file_settings.DEFAULT_MARK, file_settings.TEMPLATE_DEFAULT)), ("setup", file_settings.FIELD, "origins", _ANY): frozenset(("file_header", "default", file_settings.OFF)),
        **{(*place, "defaults", "step"): frozenset((sampler_defaults.STEP,)) for place in (("setup", file_settings.FIELD), ("setup", "model", "sampler"), ("setup", "overrides", "value"))},
        ("setup", "overrides", "value", "asked"): components, ("setup", "overrides", "value", "not_asked"): components,  # of `components`
        ("setup", "overrides", "value", _ANY): panels,  # of `extras` and `extension`, by benchmark
        ("setup", "model", "source", "locator"): locator,
        ("setup", "machine", "gpus", "memory.total"): _WHOLE_MIB.fullmatch,  # a card's memory in MiB
        ("batch", "components", _ANY, "whole"): panels,
        **{("setup", "reasoning_confirmed", "template", *place): words for place, words in template.items()},
        **{(*rows, *place): words for rows in _ROWS for place, words in row.items()}}


def _queue_field() -> str:
    """The lane's name for what a row says of a benchmark that was asked in one queue with others."""
    from . import public_harness_queue as queue
    return queue.FIELD


def _proven(at: Tuple[str, ...], text: str, own: Mapping[Tuple[str, ...], Any]) -> bool:
    """Whether this text, at this place, is Runner's own by what it is: a word that Runner has for the place, or the one form that Runner writes there.
    A place that is not in `own` proves nothing, whatever the text looks like."""
    words = own.get(at)
    if words is None and len(at) > 1:
        words = own.get((*at[:-1], _ANY)) or own.get((*at[:-2], _ANY, at[-1]))
    return words is not None and (bool(words(text)) if callable(words) else text in words) and not _names_a_place(text)


def _python_override(at: Tuple[str, ...], found: Any) -> Optional[str]:
    """The text of a `python` override that is not sent: what the probe of a Python that was given by hand printed, where that is more than its version.
    None for every other value. The run keeps only a version since this was found, and a folder from before can hold a wrapper's whole line."""
    from . import capability_index_evidence as evidence
    if at != ("setup", "overrides") or not isinstance(found, dict) or found.get("name") != "python" or not isinstance(found.get("value"), str):
        return None
    return None if evidence.python_said(found["value"]) == found["value"] else found["value"]


def _python_not_known() -> str:
    from . import capability_index_evidence as evidence
    return evidence.PYTHON_NOT_KNOWN


def _spellings(text: str) -> List[str]:
    """The text, and what it says behind `%20` and the like."""
    found = [text]
    while len(found) < 4 and urllib.parse.unquote(found[-1]) != found[-1]:
        found.append(urllib.parse.unquote(found[-1]))
    return found


def _without_links(text: str, *rules: Any) -> str:
    """The text without the links that one of these rules allows."""
    return _LINK.sub(lambda found: " " if any(rule.fullmatch(found.group(0).rstrip(".,;:!?")) for rule in rules) else found.group(0), text)


def _names_a_place(text: str) -> bool:
    """Whether something in the text looks like a path, a home folder or a machine. A link to a public page does not, and neither does `12/30`."""
    return any(_PLACE.search(_NO_PATH.sub(" ", _without_links(one, _SOURCE, _MODEL_URL, _PUBLIC_LINK))) for one in _spellings(text))


def _names_somebody(text: str, names: Iterable[str]) -> bool:
    """Whether one of these names stands in the text as a word, also as part of `name-q4` or `name's`. In a pinned link to a model it is the publisher's."""
    said = [_without_links(one, _SOURCE, _MODEL_URL) for one in _spellings(text)]
    return any(re.search(r"(?<![^\W_])%s(?![^\W_])" % re.escape(name), one, re.IGNORECASE) for name in names for one in said)


def _reason(text: str, names: Iterable[str]) -> str:
    """The reason whole, or fixed words in its place. Never a part of it: where a path ends cannot be told from the words behind it."""
    if _OWN_REASONS.fullmatch(text) or not (_names_a_place(text) or _names_somebody(text, names)):
        return text
    begins = _BEGINNING.match(text)
    return (begins.group(0) if begins else "") + _fixed(text, LEFT_OUT, _ABOUT)


def is_a_pinned_link(text: str) -> bool:
    """Whether this is a file of a Hugging Face repository at a full commit, and nothing more: the only link that a sampler may quote."""
    return bool(_SOURCE.fullmatch(text))


def is_a_repository(text: str) -> bool:
    return bool(_REPOSITORY.fullmatch(text))


def is_a_field(key: str) -> bool:
    """Whether a value under this name is read by a program, and is no sentence for a person."""
    return key in _FIELDS or key in _CODES or key.endswith("sha256")


def without_local_folders(value: Any, folders: Iterable[Path], users: Iterable[Optional[str]] = ()) -> Any:
    """The report as it may leave this machine: no path, no account's name and no machine's name in any reason that another program gave.

    A reason that holds one goes whole, and a fixed sentence stands in its place, also where Runner's own sentences quote it. Taking only the path out
    is not safe: "no room in /Volumes/Model Drive/x" does not say where the path ends. `users` are the names of this machine and its user, and
    the accounts that a path in the report or in `folders` names are added, because a run can come from another machine.
    A field that a program compares is never changed for a name in it: the tier stays `quick` where the user is called so. One that holds
    a path is no such field, and is treated as a reason. In a field that is not known here, one of Runner's own words for that place stays too,
    and so does the time of a measurement in the place of one (`_proven`): the level stays `high` where the user is called so. Any other
    text there is a reason. Why a measurement was not made is sent only where it is one of the measurement's own sentences, and otherwise as one
    fixed sentence, whoever the user is: a folder can come from another machine. The version of a Python that was given by hand is sent only
    as a version: what else its probe printed is not sent, and the report says that the version is not known.
    """
    texts: List[Tuple[Tuple[str, ...], str, str]] = []
    setup = value.get("setup") if isinstance(value, dict) else None
    model = setup.get("model") if isinstance(setup, dict) else None
    if isinstance(model, dict) and split_model.FIELD in model and split_model.report_problem(model[split_model.FIELD]):  # then nothing else can stand in it than its format, digests and numbers
        raise lane.HarnessError("the report's split manifest is not one that Runner writes, so the report is not sent: %s" % split_model.report_problem(model[split_model.FIELD]))

    def kind(key: str, above: str) -> str:
        return above if above in _BY_COMPONENT else _MANIFEST_FORMAT if (above, key) == (split_model.FIELD, "format") else key

    def own_sentence(key: str, at: Tuple[str, ...]) -> bool:
        return key in _OWN_SENTENCES and at[-3:] != _MEASUREMENT_REASON

    def listen(found: Any, key: str, at: Tuple[str, ...]) -> None:
        if isinstance(found, str):
            texts.append((at, key, found))
        if _python_override(at, found) is not None:
            texts.append((at, "", found["value"]))  # no field any more: a reason, for the sentences that quote it
        for name, one in found.items() if isinstance(found, dict) else ((key, one) for one in found) if isinstance(found, list) else ():
            listen(one, kind(str(name), key) if isinstance(found, dict) else key, (*at, str(name)) if isinstance(found, dict) else at)

    def is_field(key: str, text: str) -> bool:
        if key == _MANIFEST_FORMAT:
            return text == split_model.FORMAT
        return (key in _FIELDS or key.endswith("sha256") or key in _CODES and bool(re.fullmatch(r"[\w.:+-]*", text))) and (key == "repository" and bool(_REPOSITORY.fullmatch(text)) or not _names_a_place(text))

    listen(value, "", ())
    names = {name for name in users if name}
    names |= {name.split(".")[0] for name in names}  # a machine's name without its network's
    for text in (*(text for _at, _key, text in texts), *map(str, folders)):
        for account in (account for one in _spellings(text) for account in _ACCOUNT.findall(_without_links(one, _PUBLIC_LINK)) if account.lower() != "shared"):
            names |= {account.strip(), account.split()[0] if account.split() else ""}
    names = {name for name in names if len(name) > 1}
    own = _own_words()
    # A reason is what no program compares, what is none of Runner's own sentences, and what is not proven to be Runner's own word in its place.
    changed = {text: _reason(text, names) for at, key, text in texts if not own_sentence(key, at) and not is_field(key, text) and not _proven(at, text, own)}
    changed = {text: sent for text, sent in changed.items() if text != sent}
    quoted = re.compile("|".join(map(re.escape, sorted(changed, key=len, reverse=True)))) if changed else None

    def sendable(found: Any, key: str, at: Tuple[str, ...]) -> Any:
        if isinstance(found, str):
            if is_field(key, found):
                return found
            if not own_sentence(key, at):
                return found if _proven(at, found, own) else MEASUREMENT_FAILED if at[-3:] == _MEASUREMENT_REASON else changed.get(found, found)
            found = quoted.sub(lambda match: changed[match.group(0)], found) if quoted else found
            return LEFT_OUT if _names_a_place(found) else found
        if isinstance(found, list):
            return [sendable(one, key, at) for one in found]
        if _python_override(at, found) is not None:
            found = {**found, "value": _python_not_known()}
        return {LEFT_OUT if isinstance(name, str) and _names_a_place(name) else name: sendable(one, kind(str(name), key), (*at, str(name))) for name, one in found.items()} \
            if isinstance(found, dict) else found
    return sendable(value, "", ())


def for_the_hub(report: Mapping[str, Any]) -> Dict[str, Any]:
    """An index report as it is sent. The Hub's queue takes a report of any kind only with `publishable: false`, its mark for what is none of its older, verified result
    bundles, and refuses every other one with HTTP 400. So the mark is put on here, on the way out. The report itself does not have it, because there it says nothing true:
    who can see a run that is sent is the Hub's own rule, as WORKER_NOTICE and DELIVER_NOTICE say. It can go when no Hub asks for it any more."""
    return {**report, "publishable": False}


def local_folders(folder: Path, setup: Mapping[str, Any], machine: Machine = Machine()) -> List[Path]:
    """The folders of this machine that a report's reasons can name, for the accounts in them: the home folder, the jobs, what the run fetches, this checkout,
    the harnesses, and where the model file is. A model file can be a link, as in Hugging Face's cache, and the run names the file it leads to."""
    place = files_folder(folder.parent, machine)
    model = Path(setup["model"]["path"]).expanduser() if "path" in setup["model"] else place / setup["model"]["file"]
    return [Path.home(), folder.parent, place, runner_root(), lane.default_cache(), model.parent, model.resolve().parent]


def left_running(record: Path, key: str) -> Dict[str, Dict[str, Any]]:
    """The notes in the index run's own record that name programs which may still run, by component."""
    try:
        return {name: note for name, note in lane._load(record)["notes"].items() if key in note}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _unconfirmed(notes: Mapping[str, Mapping[str, Any]], key: str) -> lane.CleanupUnconfirmed:
    said = "; ".join(str(note["problem"]) for note in notes.values() if note.get("problem"))
    return lane.CleanupUnconfirmed(said or "a program that the model wrote may still run", [pid for note in notes.values() for pid in note[key] or []])


def run(job: Mapping[str, Any], folder: Path, setups: Mapping[str, Mapping[str, Any]], say: Callable[[str], None], machine: Machine = Machine()) -> Dict[str, Any]:
    """Run the index for this job, or continue it, and return the report to send.

    InterruptedError when it was stopped: the same job continues later in the same folder. public_harness.CleanupUnconfirmed
    when a program that the model wrote may still run: then a person has to look before anything else starts. The run ends
    with 3 for both, so its own record and words decide which it was, however it ended. A run that ended without
    a whole index still has a report, which is returned. One that asked no question at all is refused.
    """
    if "model" in job:
        if not machine.model_fetch:
            raise lane.HarnessError("this worker was not started with --capability-index, so it fetches no model that a job names")
        setup = None
    else:
        setup = setups.get(job["setup"])
        if setup is None:
            raise lane.HarnessError("this Runner has no setup with that name")
        if SETUP_KEY not in setup:
            raise lane.HarnessError("this setup does not allow the capability index")
        if setup[SETUP_KEY].get("sampler", job["sampler"]) != job["sampler"]:
            raise lane.HarnessError("the job's sampler is not the one this setup names")
    index = index_run()
    record, key = folder / "index" / "index-run.json", index.UNSETTLED
    before = left_running(record, key)
    if before and not cleanup_hold.cleared(folder, record):  # Runner was killed after the run noted it and before the worker was held
        raise _unconfirmed(before, key)
    found = definition_for(job, index, machine)  # before anything is fetched or prepared
    with index.working_by(found) if found is not index.DEFINITION else contextlib.nullcontext():
        return _run(job, folder, setup, say, machine, index, before)


def _run(job: Mapping[str, Any], folder: Path, setup: Optional[Mapping[str, Any]], say: Callable[[str], None], machine: Machine, index: Any,
         before: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """`run`, with the index run working by the definition that the job names."""
    if machine.kept is None:
        return _run_here(job, folder, setup, say, machine, index, before)
    with getattr(index, "keeping", contextlib.nullcontext)(machine.kept):
        return _run_here(job, folder, setup, say, machine, index, before)


def _not_lost(machine: Machine, index: Any) -> None:
    """The job goes back where the folder that it was claimed with is gone."""
    if machine.kept is not None and not machine.kept.to_be_made:
        try:
            machine.kept.check()
        except Gone as error:
            raise OutOfRoom("%s: %s" % (getattr(index, "FOLDER_GONE", "the folder for models is gone"), error), False) from None


def _run_here(job: Mapping[str, Any], folder: Path, setup: Optional[Mapping[str, Any]], say: Callable[[str], None], machine: Machine, index: Any,
              before: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    record, key = folder / "index" / "index-run.json", index.UNSETTLED
    _hold_to(job, index.DEFINITION)  # what is active now, whatever put it there
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):  # and what this job's folder was begun under, where a run has written it down
        begun = lane._load(record)["setup"]["definition"]
        if begun["index"] == job["index"]:
            _hold_to(job, begun)
    if job["protocol"] != index.PROTOCOL:
        raise lane.HarnessError("this Runner's index run asks %s under %s, and no other index" % (index.INDEX, index.PROTOCOL))
    if job["tier"] not in index.TIERS:
        raise lane.HarnessError("this Runner's %s has no tier with that name" % index.INDEX)
    if "batch" in job and job["tier"] != definition.first_tier(index.DEFINITION):
        raise lane.HarnessError(_batch_words(index.DEFINITION))
    if "batch" in job and job["batch"] > most_batches(index):
        raise lane.HarnessError("this Runner's %s has batches 1 to %d and no other" % (index.INDEX, most_batches(index)))
    known: List[Tuple[str, str]] = []
    _not_lost(machine, index)
    if definition.without_a_maker(index.DEFINITION) and index.listed_as(job.get("model") or {}):
        raise lane.HarnessError("this Runner lists the job's model file with its maker's settings, which are asked under %s and not under %s" % (definition.CURRENT, index.INDEX))
    if sampler_defaults.names_them(job["sampler"]):  # of this build, this record and this kind of machine, before anything is fetched
        try:
            file_settings.defaults_here(job["sampler"], index.accelerator())
        except file_settings.NotItsSettings as error:
            raise lane.HarnessError(str(error)) from None
    if setup is None:
        try:
            setup = fetched_setup(job, index, files_folder(folder.parent, machine))
        except lane.HarnessError:
            _not_lost(machine, index)  # what was read of another folder, such as its free space, is no reason to fail the job
            raise
        manifest = setup["model"].get(split_model.FIELD)
        names = [split_model.name_of(part) for part in manifest["parts"]] if manifest else [setup["model"]["file"]]
        known = [_KNOWN[0], *(one for name in names for one in (("could not fetch %s:" % name, "the model file could not be fetched"),
                                                                ("%s is not the pinned file" % name, "the fetched model file is not the one its sha256 names"))),
                 *([("It was left as it is; move it away", "other files have the names that the parts of the model need")] if manifest else [])]
    if "settings" in job:
        _setting_here(job, index, setup["model"].get("sha256"))
    if "reasoning" in job:
        _reasoning_here(job, index, setup["model"])
    held = "settings" in job or "reasoning" in job
    if held:
        if not _recorded(job, index, setup["model"], folder / "index"):  # nothing is asked again, and what is there stays
            raise lane.HarnessError(NO_RECORD)
        if (record.is_file() or any((folder / "index" / "runs").glob("*/run.json"))) and not _held_to(job, index, setup["model"], _saved_setup(record), folder / "index"):
            raise lane.HarnessError("the folder of this job holds a run with another setup")
    words, model = arguments(job, setup, folder, cards(), machine)
    write_json_atomic(str(folder / "index-model.json"), model)
    asked = _attempts(folder / "index" / "runs")
    out, err = _Lines(say, listen_for=index.NOTHING_ELSE), _Lines(say, refusals=True, listen_for=index.NOTHING_ELSE)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), index.watched(getattr(say, "fetching", lambda stage, there, whole: None)), \
                index.for_a_job(model) if definition.without_a_maker(index.DEFINITION) else contextlib.nullcontext():  # the one place that says that a job chose this: nothing that is written down does
            code = index.main(words)
    except KeyboardInterrupt:  # a second request to stop, while the first was being followed
        raise InterruptedError from None
    except lane.CleanupUnconfirmed:
        raise
    except SystemExit:
        raise lane.HarnessError("the capability index run did not take its arguments") from None
    except Exception as error:  # the worker must outlive a fault in a program it only calls
        if type(error) is RuntimeError and str(error) in getattr(index, "LOCKED", ()):  # another run of the lane has the machine: no fault, and no attempt used
            raise lane.HarnessError("not started: this machine stayed busy with another benchmark or model server") from None
        raise lane.HarnessError("the capability index run broke off with an unexpected %s: %s" % (type(error).__name__, error)) from None
    finally:
        out.end()
        err.end()
        # A note from before a person looked stands until its benchmark is asked again. It is not a stop of this call.
        left = left_running(record, key)
        if out.heard or err.heard or (left and left != before):
            raise _unconfirmed(left, key) from None
    if code == 3:
        raise InterruptedError
    if err.refusal is not None and err.refusal.startswith(getattr(index, "STAYED_BUSY", "\0")):  # it could not even prepare beside another run
        raise lane.HarnessError("not started: this machine stayed busy with another benchmark or model server")
    if err.refusal is not None and err.refusal.startswith(getattr(index, "OVER_BUDGET", "\0")):  # what this machine could give at that moment, and no word on the model
        raise lane.HarnessError(err.refusal)  # the Hub gets what stands before the colon
    if err.refusal is not None and err.refusal.startswith(getattr(index, "STOPPED_OVER_BUDGET", "\0")):
        raise OutOfRoom(err.refusal, _attempts(folder / "index" / "runs") != asked)
    if err.refusal is not None and err.refusal.startswith(getattr(index, "FOLDER_GONE", "\0")):  # it can come back, and says nothing of the model
        raise OutOfRoom(err.refusal, _attempts(folder / "index" / "runs") != asked)
    if err.refusal is not None and err.refusal.startswith(getattr(index, "UNAVAILABLE", "\0")):
        raise OutOfRoom(err.refusal, True)  # it counts as an attempt: a figure that never comes would otherwise be waited for without end
    if err.refusal is not None:
        raise lane.HarnessError("%s: %s" % (_fixed(err.refusal, "the capability index run could not start", known), err.refusal))
    try:
        report = lane._load(folder / "index" / "index-report.json")
        rows = [row for row in report["components"] if isinstance(row, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        raise lane.HarnessError("the capability index run left no report that can be read") from None
    if code != 0 and any(row.get("gave_up") for row in rows):  # it waited and the machine stayed busy: the same folder continues
        raise lane.HarnessError("not started: this machine stayed busy with another benchmark or model server")
    if not any(row.get("answered") for row in rows):
        why = next((str(row["problem"]) for row in rows if row.get("problem")), "its report gives no reason")
        raise lane.HarnessError("%s: %s" % (_fixed(why, "the capability index run could not ask a single question"), why))
    if held:
        saved = _saved_setup(record)
        if not _recorded(job, index, setup["model"], folder / "index", _answered(report)):
            raise lane.HarnessError(NO_RECORD)
        if not _held_to(job, index, setup["model"], saved, folder / "index") or not _reports_what_was_saved(index, report, saved):
            raise lane.HarnessError(NOT_AS_ASKED if "settings" in job else NOT_ASKED_SO)
    return without_local_folders(report, local_folders(folder, setup, machine), (Path.home().name, os.environ.get("USER"), os.environ.get("LOGNAME"), socket.gethostname()))
