"""Experimental: the shared rules for two records the Hub writes without running a model.

A readiness report says what is published about running a model. An external observation is one number that a
maker or a third party reports. Runner owns their vocabulary and the rules below, so that every reader agrees on what
such a record may claim. The Hub adds its own stricter checks. Both sides test against
``tests/evidence_records_v1.examples.json``.

Neither record is evidence from a run. A reader that needs observed evidence must refuse both.
"""
from __future__ import annotations

from datetime import datetime
import json
import math
from typing import Any, Dict, Iterable, List, Optional

# Where a datum came from. Origin is not trust: being observed does not make a record usable.
EVIDENCE_CLASSES = ("observed", "replayed", "estimated", "simulated", "externally_reported")
# How far the knowledge about running a model goes. A record states the highest level reached for each fact.
EVIDENCE_LEVELS = ("discovered", "inspected", "parsed", "loaded", "executed", "benchmarked", "qualified")
# What can be said from published metadata alone. Anything higher needs a real run.
METADATA_LEVELS = EVIDENCE_LEVELS[:3]
METADATA_CLASSES = ("externally_reported", "estimated")

READINESS_VERSION = "infergrade.experimental.model_readiness.v1"
MODEL_STATES = ("available", "gated", "not_found", "disabled", "unreachable", "unreadable")
STATEMENTS = {
    None: "Nothing could be read about this model.",
    "discovered": "The model is published. Its files have not been read.",
    "inspected": "The published metadata was read. No engine build has been tested on these files.",
    "parsed": "An engine build read the metadata of a file. Whether the whole model loads has not been tested.",
}
# Names that would turn a metadata fact into a promise.
FORBIDDEN_KEYS = frozenset(("loadable", "loads", "runs", "runnable", "compatible", "supported", "works", "verified"))

OBSERVATION_VERSION = "infergrade.experimental.external_observation.v1"
OBSERVATION_CLASS = "externally_reported"
OBSERVATION_UNITS = ("percent", "index", "elo")
OBSERVATION_FIELDS = {
    "source": ("kind", "publisher", "url", "revision", "locator", "conditions_locator", "retrieved_at"),
    "model": ("id", "name_at_source", "revision", "precision"),
    "benchmark": ("name", "version", "subset", "metric", "task"),
    "harness": ("name", "version"),
    "settings": ("reasoning", "temperature", "top_p", "top_k", "reply_limit", "context_tokens", "turns", "engine", "judge"),
    "sample": ("items", "trials", "standard_error", "interval_95_half_width"),
}
OBSERVATION_TOP = frozenset(OBSERVATION_FIELDS) | {
    "schema_version", "evidence_class", "value", "unit", "run_by", "reported_on", "flags", "observation_id",
    "not_recorded", "comparability_limits"}
# A condition that was not recorded is listed under this name. The source may still state it.
NOT_RECORDED = (
    ("model_revision", "model", "revision"), ("weight_precision", "model", "precision"),
    ("benchmark_version", "benchmark", "version"), ("which_items", "benchmark", "subset"),
    ("metric", "benchmark", "metric"), ("harness", "harness", "name"), ("harness_version", "harness", "version"),
    ("reasoning_mode", "settings", "reasoning"), ("temperature", "settings", "temperature"),
    ("reply_limit", "settings", "reply_limit"), ("engine", "settings", "engine"),
    ("number_of_items", "sample", "items"), ("trials", "sample", "trials"),
)


class RecordRefused(ValueError):
    """The record claims more than it may, or lacks what every reader needs."""


def _plain_json(record: Any) -> None:
    try:
        json.dumps(record, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise RecordRefused("the record is not plain JSON")


def _facts(value: Any, path: str = "report") -> Iterable[tuple]:
    if isinstance(value, dict):
        if "level" in value:
            yield path, value
        for key, item in value.items():
            yield from _facts(item, "%s.%s" % (path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _facts(item, "%s[%d]" % (path, index))


def _keys(value: Any) -> Iterable[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def highest_level(report: Dict[str, Any]) -> Optional[str]:
    reached = [EVIDENCE_LEVELS.index(fact["level"]) for _, fact in _facts(report) if fact.get("level") in EVIDENCE_LEVELS]
    return EVIDENCE_LEVELS[max(reached)] if reached else None


def validate_readiness_report(report: Any) -> Dict[str, Any]:
    """Refuse a report that claims more than published metadata can show."""
    _plain_json(report)
    if not isinstance(report, dict) or report.get("schema_version") != READINESS_VERSION or report.get("experimental") is not True:
        raise RecordRefused("not an experimental readiness report")
    model, sources = report.get("model"), report.get("sources")
    if not isinstance(model, dict) or model.get("state") not in MODEL_STATES or not isinstance(sources, dict):
        raise RecordRefused("the model's state or the sources are missing")
    for name, source in sources.items():
        if not isinstance(source, dict) or not source.get("url") or not source.get("retrieved_at"):
            raise RecordRefused("source %s has no address or date" % name)
    for path, fact in _facts(report):
        if fact["level"] not in METADATA_LEVELS:
            raise RecordRefused("%s claims the level %s, which needs a real run" % (path, fact["level"]))
        if fact.get("evidence_class") not in METADATA_CLASSES:
            raise RecordRefused("%s has the evidence class %s" % (path, fact.get("evidence_class")))
        if not isinstance(fact.get("source"), str) or fact["source"] not in sources:
            raise RecordRefused("%s has no source" % path)
        if fact["level"] == "parsed" and not (fact.get("tested") is True and fact.get("build")):
            raise RecordRefused("%s says parsed without a tested build" % path)
    claimed = FORBIDDEN_KEYS.intersection(_keys(report))
    if claimed:
        raise RecordRefused("a report may not say: " + ", ".join(sorted(claimed)))
    level = highest_level({key: value for key, value in report.items() if key != "highest_level"})
    if report.get("highest_level") != level or report.get("statement") != STATEMENTS[level]:
        raise RecordRefused("the summary does not follow from the facts")
    if report.get("not_tested") != list(EVIDENCE_LEVELS[3:]):
        raise RecordRefused("the report must name the levels it does not cover")
    return report


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_time(value: Any, layout: str) -> bool:
    try:
        datetime.strptime(value, layout)
        return True
    except (TypeError, ValueError):
        return False


def not_recorded(record: Dict[str, Any]) -> List[str]:
    return [name for name, part, field in NOT_RECORDED if record[part][field] is None]


def validate_external_observation(record: Any) -> Dict[str, Any]:
    """Refuse an observation without its source and date, with another class, or with free text."""
    _plain_json(record)
    if not isinstance(record, dict) or set(record) != OBSERVATION_TOP:
        raise RecordRefused("the observation does not have exactly its fields")
    for name, fields in OBSERVATION_FIELDS.items():
        part = record[name]
        if not isinstance(part, dict) or set(part) != set(fields):
            raise RecordRefused("%s does not have exactly its fields" % name)
        for field, value in part.items():
            if value is None or _number(value):
                continue
            if not isinstance(value, str) or not value.strip() or len(value) > 300 or not value.isprintable():
                raise RecordRefused("%s.%s is neither a name nor a number" % (name, field))
    if record["schema_version"] != OBSERVATION_VERSION or record["evidence_class"] != OBSERVATION_CLASS:
        raise RecordRefused("an external observation has the class %s and no other" % OBSERVATION_CLASS)
    source = record["source"]
    if not isinstance(source["url"], str) or not source["url"].startswith("https://"):
        raise RecordRefused("the source has no usable address")
    if not _is_time(source["retrieved_at"], "%Y-%m-%dT%H:%M:%SZ"):
        raise RecordRefused("the source has no retrieval date")
    if source["kind"] not in ("maker", "third_party") or not isinstance(source["publisher"], str):
        raise RecordRefused("the source does not say who published it")
    if not isinstance(record["model"]["id"], str) or not isinstance(record["benchmark"]["name"], str):
        raise RecordRefused("the model or the benchmark is not named")
    if record["run_by"] not in ("maker", "third_party", "unknown") or record["unit"] not in OBSERVATION_UNITS:
        raise RecordRefused("who ran it or the unit is not one of the allowed names")
    if record["reported_on"] is not None and not _is_time(record["reported_on"], "%Y-%m-%d"):
        raise RecordRefused("reported_on is not a date")
    if not _number(record["value"]) or (record["unit"] == "percent" and not 0 <= record["value"] <= 100):
        raise RecordRefused("the value is not a number in its range")
    for name in ("flags", "comparability_limits"):
        if not isinstance(record[name], list) or not all(isinstance(item, str) for item in record[name]):
            raise RecordRefused("%s is not a list of names" % name)
    if not isinstance(record["observation_id"], str) or record["not_recorded"] != not_recorded(record):
        raise RecordRefused("what was not recorded must be listed as it is")
    return record


def usable_as_observed(record: Any) -> bool:
    """Always False. Neither record comes from a run, whatever it says about itself."""
    return False
