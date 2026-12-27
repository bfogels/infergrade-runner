"""Experimental: the rules for two records the Hub writes without running a model.

A readiness report says what is published about running a model. An external observation is one number that a
maker or a third party reports. Runner owns their vocabulary and the rules below, so that every reader agrees on what
such a record may claim. The Hub uses an identical copy of this file and adds checks of its own, such as which
address a publisher may speak from. Both sides test against ``tests/evidence_records_v1.examples.json``.

Neither record is evidence from inference. A reader that needs a measured result must refuse both. The one thing
either may call observed is a test in which a named engine build read a named file's metadata.

This file uses the standard library only and imports nothing from Runner, so that the copy runs unchanged.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

# Where a datum came from. Origin is not trust: being observed does not make a record usable.
EVIDENCE_CLASSES = ("observed", "replayed", "estimated", "simulated", "externally_reported")
# How far the knowledge about running a model goes. A record states the highest level reached for each fact.
EVIDENCE_LEVELS = ("discovered", "inspected", "parsed", "loaded", "executed", "benchmarked", "qualified")
# What can be said from published metadata alone. Anything higher needs a real run.
METADATA_LEVELS = EVIDENCE_LEVELS[:3]
METADATA_CLASSES = ("externally_reported", "estimated")
MAX_DEPTH = 24

READINESS_VERSION = "infergrade.experimental.model_readiness.v1"
MODEL_STATES = ("available", "gated", "not_found", "disabled", "unreachable", "unreadable")
STATEMENTS = {
    None: "Nothing could be read about this model.",
    "discovered": "The model is published. Its files have not been read.",
    "inspected": "The published metadata was read. No engine build has been tested on these files.",
    "parsed": "An engine build read the metadata of a file. Whether the whole model loads has not been tested.",
}
# Every key a report may use. The Hub is the only writer, so a key that is not here is refused. That leaves no place
# for a result, a fit or a promise. Names of sources and of machines are free, and are checked as names.
REPORT_KEYS = frozenset((
    "all_parts_listed", "applies_to", "architecture", "build", "cache_bytes", "cache_heads", "cache_type", "chat_template",
    "configuration", "context_per_session_tokens", "context_tokens", "contribute", "created_at", "custom_name",
    "downloads_30_days", "engine", "engine_sha256", "engine_support", "estimates", "evidence_class", "experimental",
    "failure", "file", "file_metadata", "file_sha256", "files", "finding", "generated_at", "geometry", "head_size", "heads",
    "high_bytes", "highest_level", "id", "in_gguf", "kind", "layers", "layout_reasons", "level", "licence", "lineage", "link",
    "low_bytes", "machines", "made_from", "made_from_this_model", "maker", "memory", "missing", "model", "model_bytes",
    "more_of_this_model", "name", "needs_own_code", "not_tested", "of", "off", "on", "other_options",
    "overhead_high_bytes", "overhead_low_bytes", "parallel_sessions", "parameters", "parts", "platform", "policy_id",
    "prompt_ends_with", "prompt_test", "published", "publisher", "quantization_search", "quantizations", "read_from",
    "read_to_the_end", "reason", "reasons", "recommended_settings", "relation", "renamed_to", "repositories_not_shown",
    "repository", "retrieved_at", "revision", "same_text", "schema_version", "scheme", "setting", "sha256", "size_bytes",
    "source", "sources", "state", "stated_by", "statement", "status", "switch", "switch_changes_prompt",
    "template_is_not_the_makers", "tested", "tokenizer", "tokenizer_rules", "total", "trained_context", "unread_files",
    "unset", "unset_is_like", "url", "value", "width"))
# The two places where names are free: the report's sources, and the machines an estimate is set against.
_FREE_NAMES_AT = re.compile(r"report\.sources|report\.memory\.estimates\[[0-9]+\]\.machines")
_TESTED_AT = re.compile(r"report\.engine_support\[[0-9]+\]")
MACHINE_WORDS = ("within_estimate", "tight_by_estimate", "over_by_estimate", "unknown")
# A test in which an engine build read a file's metadata. It may hold these keys and nothing else.
TESTED_FACT_KEYS = frozenset(("level", "evidence_class", "source", "tested", "build", "engine", "platform", "finding",
                              "engine_sha256", "file_sha256"))
TESTED_FINDINGS = {"metadata_and_word_list_read": "parsed", "refused_the_metadata": "inspected", "did_not_finish": "inspected"}
# The only words a report may put under "state", "status" or "finding".
STATE_WORDS = frozenset(MODEL_STATES + (
    "published", "too_large", "malformed", "rendered", "no_template", "template_too_long", "took_too_long",
    "renderer_stopped", "renderer_not_bounded", "used_too_much_memory", "prompt_too_long", "renderer_not_installed",
    "template_failed", "estimated", "unknown", "named_in_source", "not_named_in_source", "metadata_and_word_list_read",
    "refused_the_metadata", "did_not_finish"))

OBSERVATION_VERSION = "infergrade.experimental.external_observation.v1"
OBSERVATION_CLASS = "externally_reported"
OBSERVATION_UNITS = ("percent", "index", "elo")
OBSERVATION_FLAGS = ("pending_confirmation_at_source", "read_from_a_chart_at_source", "images_were_downsampled",
                     "the_source_says_more")
OBSERVATION_FIELDS = {
    "source": ("kind", "publisher", "url", "revision", "locator", "conditions_locator", "retrieved_at"),
    "model": ("id", "name_at_source", "revision", "precision"),
    "benchmark": ("name", "version", "subset", "metric", "task"),
    "harness": ("name", "version"),
    "settings": ("reasoning", "temperature", "top_p", "top_k", "reply_limit", "context_tokens", "turns", "engine", "judge"),
    "sample": ("items", "trials", "standard_error", "interval_95_half_width"),
}
_DERIVED = ("observation_id", "not_recorded", "comparability_limits")
OBSERVATION_TOP = frozenset(OBSERVATION_FIELDS) | frozenset(_DERIVED) | {
    "schema_version", "evidence_class", "value", "unit", "run_by", "reported_on", "flags"}
# A condition that was not recorded is listed under this name. The source may still state it.
NOT_RECORDED = (
    ("model_revision", "model", "revision"), ("weight_precision", "model", "precision"),
    ("benchmark_version", "benchmark", "version"), ("which_items", "benchmark", "subset"),
    ("metric", "benchmark", "metric"), ("harness", "harness", "name"), ("harness_version", "harness", "version"),
    ("reasoning_mode", "settings", "reasoning"), ("temperature", "settings", "temperature"),
    ("reply_limit", "settings", "reply_limit"), ("engine", "settings", "engine"),
    ("number_of_items", "sample", "items"), ("trials", "sample", "trials"),
)
_COUNTS = ("items", "trials", "top_k", "turns")
_NUMBERS_ONLY = _COUNTS + ("temperature", "top_p", "standard_error", "interval_95_half_width")
# Benchmarks where a model grades the answers, or the score depends on live tools.
_JUDGED = ("hle", "humanity", "gdpval", "browsecomp", "aa-lcr", "mcp-atlas", "briefcase", "omniscience")
_MODEL = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DIGEST = re.compile(r"[0-9a-f]{64}")


class RecordRefused(ValueError):
    """The record claims more than it may, or lacks what every reader needs."""


# --- Shared -----------------------------------------------------------------------------------------------------------

def _guarded(check):
    """Odd input ends as a refusal, never as another error."""
    def checked(record: Any, *more: Any) -> Dict[str, Any]:
        try:
            json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
        except (ValueError, TypeError, RecursionError, OverflowError):
            raise RecordRefused("the record is not plain JSON")
        try:
            return check(record, *more)
        except (RecursionError, OverflowError, KeyError, TypeError, AttributeError) as exc:
            raise RecordRefused("the record is malformed (%s)" % exc.__class__.__name__)
    checked.__doc__, checked.__name__ = check.__doc__, check.__name__
    return checked


def _dicts(value: Any, path: str = "report", depth: int = 0) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Every dict in a record with its path. A record nested deeper than any real one is refused."""
    if depth > MAX_DEPTH:
        raise RecordRefused("the record is nested too deeply")
    if isinstance(value, dict):
        yield path, value
        for key, item in value.items():
            if not isinstance(key, str):
                raise RecordRefused("a key is not a name")
            yield from _dicts(item, "%s.%s" % (path, key), depth + 1)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _dicts(item, "%s[%d]" % (path, index), depth + 1)


def _number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_time(value: Any) -> bool:
    """A UTC time to the second, written in full, such as 2026-12-20T03:00:00Z."""
    if not isinstance(value, str) or not _TIME.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        return True
    except ValueError:
        return False


def is_day(value: Any) -> bool:
    if not isinstance(value, str) or not _DAY.fullmatch(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def is_web_address(value: Any) -> bool:
    """A plain HTTPS address with a host, without user name, port or blanks."""
    if not isinstance(value, str) or len(value) > 300 or not value.isprintable() or any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        return parts.scheme == "https" and bool(parts.hostname) and parts.netloc.lower() == parts.hostname
    except ValueError:
        return False


def is_name(value: Any, longest: int = 60, words: int = 8) -> bool:
    """A name or a short label. A sentence is too long for this, and so is anything with a line break."""
    return (isinstance(value, str) and 0 < len(value) <= longest and value == value.strip() and value.isprintable()
            and len(value.split()) <= words)


# --- Readiness reports ------------------------------------------------------------------------------------------------

def _is_fact(item: Dict[str, Any]) -> bool:
    return "level" in item


def highest_level(report: Dict[str, Any]) -> Optional[str]:
    reached = [EVIDENCE_LEVELS.index(item["level"]) for _, item in _dicts(report)
               if _is_fact(item) and item["level"] in EVIDENCE_LEVELS]
    return EVIDENCE_LEVELS[max(reached)] if reached else None


@_guarded
def validate_readiness_report(report: Any) -> Dict[str, Any]:
    """Refuse a report that claims more than published metadata can show."""
    if not isinstance(report, dict) or report.get("schema_version") != READINESS_VERSION or report.get("experimental") is not True:
        raise RecordRefused("not an experimental readiness report")
    model, sources = report.get("model"), report.get("sources")
    if not isinstance(model, dict) or model.get("state") not in MODEL_STATES or not is_name(model.get("id"), 200):
        raise RecordRefused("the model's name or state is missing")
    if not isinstance(sources, dict):
        raise RecordRefused("the sources are missing")
    for name, source in sources.items():
        if not isinstance(source, dict) or not is_web_address(source.get("url")) or not is_time(source.get("retrieved_at")):
            raise RecordRefused("source %s has no address or date" % name)
    for path, item in _dicts(report):
        free = bool(_FREE_NAMES_AT.fullmatch(path))
        for key in item:
            if not (is_name(key, 80, 1) and not set(key) & set(".[]") if free else key in REPORT_KEYS):
                raise RecordRefused("a report may not say: " + str(key)[:40])
        if path.endswith(".machines") and any(value not in MACHINE_WORDS for value in item.values()):
            raise RecordRefused("%s holds more than an estimate's word for each machine" % path)
        for key in ("state", "status", "finding"):
            if key in item and (not isinstance(item[key], str) or item[key] not in STATE_WORDS):
                raise RecordRefused("%s.%s is not one of the allowed words" % (path, key))
        if not _is_fact(item):
            if "evidence_class" in item:
                raise RecordRefused("%s has an evidence class without a level" % path)
            continue
        if item["level"] not in EVIDENCE_LEVELS:
            raise RecordRefused("%s has an unknown level" % path)
        if item["level"] not in METADATA_LEVELS:
            raise RecordRefused("%s claims the level %s, which needs a real run" % (path, item["level"]))
        if item.get("evidence_class") == "observed":
            # The one thing that can be observed here: a named engine build reading a named file's metadata, in a test.
            if not (set(item) == TESTED_FACT_KEYS and item["tested"] is True and is_name(item["build"], 40, 1)
                    and is_name(item["engine"], 40, 1) and is_name(item["platform"], 40, 1)
                    and all(isinstance(item[name], str) and _DIGEST.fullmatch(item[name])
                            for name in ("engine_sha256", "file_sha256"))):
                raise RecordRefused("%s is observed without a tested build and both digests, or holds more" % path)
            if TESTED_FINDINGS.get(item["finding"]) != item["level"]:
                raise RecordRefused("%s has a level that its test does not give" % path)
        elif item.get("evidence_class") not in METADATA_CLASSES:
            raise RecordRefused("%s has the evidence class %s" % (path, item.get("evidence_class")))
        elif item["level"] == "parsed" or item.get("finding") in TESTED_FINDINGS:
            raise RecordRefused("%s says parsed without a tested build" % path)
        if not isinstance(item.get("source"), str) or item["source"] not in sources:
            raise RecordRefused("%s has no source" % path)
    _check_tested_facts(report)
    level = highest_level({key: value for key, value in report.items() if key != "highest_level"})
    if report.get("highest_level") != level or report.get("statement") != STATEMENTS[level]:
        raise RecordRefused("the summary does not follow from the facts")
    if report.get("not_tested") != list(EVIDENCE_LEVELS[3:]):
        raise RecordRefused("the report must name the levels it does not cover")
    memory = report.get("memory")
    for row in (memory.get("estimates") or []) if isinstance(memory, dict) else []:
        if row.get("status") == "estimated" and not _whole(row.get("cache_bytes")):
            raise RecordRefused("a memory estimate needs a computed cache, not only a file size")
    return report


def _shown_file_digests(report: Dict[str, Any]) -> set:
    """The digests that the report lists for the one file whose metadata it shows."""
    shown = report.get("file_metadata")
    rows = report.get("quantizations")
    if not isinstance(shown, dict) or not _is_fact(shown) or not isinstance(rows, list):
        return set()
    found = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("repository") != shown.get("repository") or not isinstance(row.get("files"), list):
            continue
        for file in row["files"]:
            if isinstance(file, dict) and file.get("file") == shown.get("file") and isinstance(shown.get("file"), str):
                found.add(file.get("sha256") if isinstance(file.get("sha256"), str) else None)
    return found


def _check_tested_facts(report: Dict[str, Any]) -> None:
    """A tested fact is about the file that the report shows, sits with the engine facts, and is not contradicted."""
    digests = _shown_file_digests(report)
    seen = set()
    for path, item in _dicts(report):
        if not _is_fact(item) or item.get("evidence_class") != "observed":
            continue
        if not _TESTED_AT.fullmatch(path):
            raise RecordRefused("%s is a tested fact outside the engine facts" % path)
        if digests != {item["file_sha256"]}:
            raise RecordRefused("%s is a test of a file that the report does not show" % path)
        test = (item["engine"], item["build"], item["platform"], item["file_sha256"])
        if test in seen:
            raise RecordRefused("%s repeats or contradicts another test of the same build and file" % path)
        seen.add(test)


# --- External observations --------------------------------------------------------------------------------------------

def observation_id(record: Dict[str, Any]) -> str:
    """Covers every field that is not worked out from the others. It finds edits and copies. It is not a signature."""
    stated = {key: value for key, value in record.items() if key not in _DERIVED}
    return "ext_" + hashlib.sha256(json.dumps(stated, sort_keys=True).encode()).hexdigest()[:20]


def derived_fields(record: Dict[str, Any]) -> Dict[str, List[str]]:
    absent = [name for name, part, field in NOT_RECORDED if record[part][field] is None]
    limits = []
    if record["run_by"] == "maker":
        limits.append("the_maker_ran_its_own_test")
    elif record["run_by"] == "unknown":
        limits.append("who_ran_it_is_not_recorded")
    for name in ("harness", "benchmark_version", "reasoning_mode", "weight_precision"):
        if name in absent:
            limits.append("%s_not_recorded" % name)
    if "trials" in absent and "number_of_items" in absent:
        limits.append("the_uncertainty_cannot_be_worked_out")
    if any(word in record["benchmark"]["name"].lower() for word in _JUDGED):
        limits.append("graded_by_a_model_or_dependent_on_live_tools")
    if record["unit"] != "percent":
        limits.append("the_unit_is_not_a_share_of_items")
    return {"not_recorded": absent, "comparability_limits": limits}


def check_observation_shape(record: Any) -> None:
    """Everything except the identifier and the derived lists, so that a writer can check before it fills them in."""
    if not isinstance(record, dict):
        raise RecordRefused("not a record")
    unknown = set(record) - OBSERVATION_TOP
    if unknown:
        raise RecordRefused("unknown fields: " + ", ".join(sorted(map(str, unknown))))
    for name, fields in OBSERVATION_FIELDS.items():
        part = record.get(name)
        if not isinstance(part, dict) or set(part) != set(fields):
            raise RecordRefused("%s does not have exactly its fields" % name)
        for field, value in part.items():
            if value is None or (name, field) == ("source", "url"):
                continue
            if _number(value):
                if value < 0 or (field in _COUNTS and not _whole(value)):
                    raise RecordRefused("%s.%s is not a count or is negative" % (name, field))
                continue
            if field in _NUMBERS_ONLY:
                raise RecordRefused("%s.%s is not a number" % (name, field))
            limits = (130, 5) if field.endswith("locator") else (100, 8) if field in ("id", "name_at_source") else (60, 8)
            if not is_name(value, *limits):
                raise RecordRefused("%s.%s is text, not a name or a number" % (name, field))
    if record.get("schema_version") != OBSERVATION_VERSION or record.get("evidence_class") != OBSERVATION_CLASS:
        raise RecordRefused("an external observation has the class %s and no other" % OBSERVATION_CLASS)
    source = record["source"]
    if not is_web_address(source["url"]) or urlsplit(source["url"]).fragment:
        raise RecordRefused("the source has no usable address")
    if not is_time(source["retrieved_at"]):
        raise RecordRefused("the source has no retrieval date")
    if source["kind"] not in ("maker", "third_party") or not isinstance(source["publisher"], str):
        raise RecordRefused("the source does not say who published it")
    if not isinstance(record["model"]["id"], str) or not _MODEL.fullmatch(record["model"]["id"]) \
            or not isinstance(record["benchmark"]["name"], str):
        raise RecordRefused("the model or the benchmark is not named")
    for part in ("source", "model"):
        revision = record[part]["revision"]
        if revision is not None and (not isinstance(revision, str) or not _COMMIT.fullmatch(revision)):
            raise RecordRefused("a revision is a full commit")
    if record.get("run_by") not in ("maker", "third_party", "unknown") or record.get("unit") not in OBSERVATION_UNITS:
        raise RecordRefused("who ran it or the unit is not one of the allowed names")
    if record.get("reported_on") is not None and not is_day(record["reported_on"]):
        raise RecordRefused("reported_on is not a date")
    flags = record.get("flags")
    if not isinstance(flags, list) or any(not isinstance(flag, str) or flag not in OBSERVATION_FLAGS for flag in flags) \
            or len(set(flags)) != len(flags):
        raise RecordRefused("a flag is not one of the allowed names")
    if not _number(record.get("value")) or record["value"] < 0 or (record["unit"] == "percent" and record["value"] > 100):
        raise RecordRefused("the value is not a number in its range")


@_guarded
def validate_external_observation(record: Any) -> Dict[str, Any]:
    """Refuse an observation without its source and date, with another class, with free text, or edited."""
    check_observation_shape(record)
    if set(record) != OBSERVATION_TOP:
        raise RecordRefused("the observation does not have exactly its fields")
    if record["observation_id"] != observation_id(record):
        raise RecordRefused("the identifier does not belong to this record")
    if any(record[name] != value for name, value in derived_fields(record).items()):
        raise RecordRefused("what was not recorded must be listed as it is")
    return record


def usable_as_observed(record: Any) -> bool:
    """Always False. Neither record comes from a run, whatever it says about itself."""
    return False
