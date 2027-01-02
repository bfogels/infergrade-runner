"""The sampler defaults of the llama-server builds that the index pins, from a reviewed record: step S4 of the settings rule, for capability-index-v0.2.1.

`runtime/llama_cpp_sampler_defaults.json` has for each pinned build a `record`: the seven settings that a model card, a file's header or a job can name, as the build's own source has
them, with the file, its digest at the build's commit and the line of each. The digest of every record is pinned here (`RECORDS`), so nobody changes one without changing this module. It is
of that build's record alone: a record for a later build changes no earlier one's name.

The source alone does not show what a server applies to a request. So beside each record stands for which archives of that build it was `checked` on a running server
(`scripts/check_llama_cpp_sampler_defaults.py`): with the command line and the requests of this lane, for a file whose header names no sampler, and for one whose header does. Without that
check an archive has no defaults here, whatever the record says: `of` gives none, no worker offers step S4, and no job for it runs.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

from . import llama_cpp_builds
from .paths import runner_root

FILE = "runtime/llama_cpp_sampler_defaults.json"
FORMAT = "infergrade.llama_cpp_sampler_defaults.v1"
CHECK = "sampler-defaults-check-1"  # what a check did. A check that shows less, or another thing, needs another name
STEP, NAMED = "S4", ("step", "build", "record_sha256")  # the step of the settings rule, and the fields by which a job, an offer and a report name the defaults
SETTINGS = ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty")
# The digest of each build's record, by the lane's own digest of a JSON value. A new pin of a build needs a record that somebody read, and its digest here.
RECORDS = {"b13714": "d5c98cf91368271a2f073297ac9774900c1b55abc09f839ac344061805088f2f",
           "b13368": "17df3fcf28aef0418edfbd1c700f1299bd555c800c48adcef656518fbff3a8f4"}
CHECKS = ("the_server_says_them_itself", "a_request_without_settings_gets_them", "a_request_with_all_seven_gets_them", "a_header_goes_before_them", "a_request_goes_before_a_header", "the_order_is_the_lanes")


class NoDefaults(ValueError):
    """There are no defaults for this build and archive. The words say why, and name no folder."""


def _entry(build: str) -> Mapping[str, Any]:
    from . import public_harness as lane
    try:
        found = lane._load(runner_root() / FILE)["builds"][build]
        record = found["record"]
        whole = record["format"] == FORMAT and record["build"] == build and set(record["settings"]) == set(SETTINGS) and lane._digest(record) == RECORDS.get(build) \
            and record["commit"] == llama_cpp_builds.table()["builds"][build]["source"]["commit"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        raise NoDefaults("there is no reviewed record of the sampler defaults of llama.cpp %s" % build) from None
    if not whole:
        raise NoDefaults("the record of the sampler defaults of llama.cpp %s is not the one that was reviewed" % build)
    return found


def _was_checked(found: Mapping[str, Any], build: str, kind: str) -> bool:
    """Whether the record was held to a running server of this very archive: by both digests of the archive, by the name of the check, and with every part of it."""
    held, archive = (found.get("checked") or {}).get(kind), llama_cpp_builds.archive(kind, build)
    return isinstance(held, dict) and archive is not None and held.get("check") == CHECK and held.get("record_sha256") == RECORDS[build] \
        and all(held.get(name) == archive[name] for name in ("server_sha256", "beside_server_sha256")) and held.get("showed") == list(CHECKS)


def of(kind: str, build: Optional[str] = None) -> Dict[str, Any]:
    """The defaults of this build's server for this kind of machine, the current build without one: `settings`, `named` (how a job names them) and `source` (where they were read, as the
    settings rule cites it). Raises NoDefaults where there is no reviewed record, or where nobody has held it to that server."""
    build = build or llama_cpp_builds.current()
    found = _entry(build)
    if not _was_checked(found, build, kind):
        raise NoDefaults("the sampler defaults of llama.cpp %s were not checked on its server for this kind of machine" % build)
    return {"settings": dict(found["record"]["settings"]), "named": {"step": STEP, "build": build, "record_sha256": RECORDS[build]}, "source": source(found["record"])}


def offered(kind: str) -> Optional[Dict[str, str]]:
    """What a worker on this kind of machine says of step S4: the defaults that its pinned server has, by their names. None where it has none to say."""
    try:
        return of(kind)["named"]
    except NoDefaults:
        return None


def source(record: Mapping[str, Any]) -> str:
    """Where a record's settings were read, in one line: the build, its commit, the file and its digest. It is no link, and no page of a model."""
    return "llama.cpp %s %s: %s, sha256 %s" % (record["build"], record["commit"], record["source"]["file"], record["source"]["sha256"])


def names_them(sampler: Any) -> bool:
    """Whether a sampler says that it is a server's own defaults, in the place of a page that names it. Nothing has both, so neither is ever taken for the other."""
    return isinstance(sampler, Mapping) and "defaults" in sampler


def named_problem(value: Any) -> Optional[str]:
    """Why this does not name the defaults of a build, or None. Word for word the Hub's rule for a job."""
    if not isinstance(value, dict) or set(value) != set(NAMED) or not all(isinstance(one, str) for one in value.values()):
        return "sampler.defaults must have exactly step, build and record_sha256"
    if value["step"] != STEP:
        return "sampler.defaults.step must be S4"
    if not re.fullmatch(r"b[0-9]{1,7}", value["build"]) or not re.fullmatch(r"[0-9a-f]{64}", value["record_sha256"]):
        return "sampler.defaults must name a build of llama.cpp and the 64 hexadecimal digits of its record's SHA-256"
    return None
