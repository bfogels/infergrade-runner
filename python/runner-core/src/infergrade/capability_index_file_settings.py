"""The settings of a model file where InferGrade could not establish the maker's from the available records: what capability-index-v0.2.1 asks it with, and where each of them is from.

A run under that definition is of a file for which the settings rule (`settings_rule`) ends at its step S3 or S4. At S3 the file's own header names the sampler, and nobody has established
that its publisher is the model's maker. At S4 the header names no usable one either, and the file is asked with the pinned server's own defaults (`llama_cpp_sampler_defaults`). Which files those are follows from the maker's documents, which Runner does not read. The Hub applies the rule and names the step in its choice of
the index. What Runner knows for itself is held here, for every such run:

- the file is none that Runner lists: a listed file has its maker's settings;
- at S3 the sampler is quoted from the very file that is asked, at its commit, and **the header of the file on this machine names exactly these settings**, by the rule's own reading of
  it. What it does not name is switched off;
- at S4 the sampler cites no page. It names the build and the record of its defaults. That build is the one that this machine runs, by both digests of its server, the record is the one that
  was reviewed and held to that server, and the settings are the record's, all seven. The header, which has to read to its end, names no usable settings: none, or some without a
  temperature. Those are not used: a request names all seven, and what a request names goes before a header.

A sampler has the one form or the other, and the step follows from the form and never from the numbers.
That a job chose this file and this step is known from the worker alone (`capability_index.for_a_job`), and from nothing that a file says. Nothing here runs for any other index. The rule is loaded only when a run needs it.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional

from . import capability_index_batches as batches, gguf, llama_cpp_sampler_defaults as defaults, split_model

RULE, STEP = "v1", "S3"  # of the settings rule, and the step of a file that names its own settings. The other one is `defaults.STEP`
MARK, DEFAULT_MARK, TEMPLATE_DEFAULT = "file_settings", "default_settings", "template_default_thinking"  # the rule's own names for the marks that such a run can have
FIELD = "settings_rule"  # in a run's setup
OFF = "off"  # where a setting is from that the header does not name
_LINK = re.compile(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/(?:resolve|blob)/([0-9a-f]{40})/([\w./+-]+)", re.ASCII)
# What is wrong with a file, in words that a Hub may be told.
NO_HEADER, NO_SETTINGS = "the model file's own header cannot be read", "the model file's own header names no settings"
NOT_USABLE, ANOTHER = "the model file's own header names a setting that cannot be used", "the model file's own header does not name the settings that the job quotes"
NAMES_USABLE = "the model file's own header names usable settings, so it is not asked with the server's defaults"
ANOTHER_SERVER, NOT_THE_RECORDS = "the server is not the one whose sampler defaults the job names", "the job's sampler is not the one of the defaults that it names"
OTHER_DEFAULTS = "the job names other sampler defaults than those of the llama.cpp build that this Runner has for this machine"
WORDS = (NO_HEADER, NO_SETTINGS, NOT_USABLE, ANOTHER, NAMES_USABLE, ANOTHER_SERVER, NOT_THE_RECORDS, OTHER_DEFAULTS)


class NotItsSettings(ValueError):
    """This file is not asked with these settings under this index. The words are one of those above, or say what is not on record of a server's defaults."""


def link_of(model: Mapping[str, Any]) -> Optional[str]:
    """The pinned link of a model file as a job names it. Of a model in several files it is the first one's, which has the header."""
    if split_model.FIELD in model:
        try:
            return str(model[split_model.FIELD]["parts"][0]["url"])
        except (KeyError, TypeError, IndexError):
            return None
    return model.get("url")


def cited_from_itself(model: Mapping[str, Any], sampler: Mapping[str, Any]) -> bool:
    """Whether a sampler's source is this very model file, at its commit."""
    link, source = link_of(model), sampler.get("source")
    file, cited = (_LINK.fullmatch(one) if isinstance(one, str) else None for one in (link, source))
    return bool(file and cited and file.groups() == cited.groups())


def step_of(sampler: Mapping[str, Any]) -> str:
    """The step of the settings rule that a sampler is of, by its form."""
    return defaults.STEP if defaults.names_them(sampler) else STEP


def defaults_here(sampler: Mapping[str, Any], kind: str) -> Dict[str, Any]:
    """The defaults that this sampler names, where they are those of the pinned server for this kind of machine. Asked before anything is fetched, and again of the server that was. Raises
    `NotItsSettings` for another build or record, for defaults that nobody held to that server, and for settings that are not the record's."""
    try:
        own = defaults.of(kind)
    except defaults.NoDefaults as error:
        raise NotItsSettings(str(error)) from None
    if sampler["defaults"] != own["named"]:
        raise NotItsSettings(OTHER_DEFAULTS)
    if sampler["settings"] != own["settings"]:
        raise NotItsSettings(NOT_THE_RECORDS)
    return own


def _of_the_server(model: Mapping[str, Any], kind: str, programs: Any) -> Dict[str, Any]:
    """The defaults of the server that was fetched, by both of its digests (`programs`), and of no other."""
    from . import llama_cpp_builds
    own, pin = defaults_here(model["sampler"], kind), llama_cpp_builds.archive(kind) or {}
    if None in programs or tuple(programs) != (pin.get("server_sha256"), pin.get("beside_server_sha256")):
        raise NotItsSettings(ANOTHER_SERVER)
    return own


def of_run(model: Mapping[str, Any], path: Path, sha256: str, sent: Mapping[str, Any], kind: str = "", programs: Any = (None, None)) -> Dict[str, Any]:
    """What the setup of a run records of its settings (`FIELD`), from the header of the file that is asked: for each setting that a maker, a file or a job can name, where it is from. What
    Runner sends beside those with every request of every run is no such setting, and stands in `sampler_sent`. `path`: the file, or the first of several. `sent`: every setting that is sent
    with a request. `kind` and `programs`: the kind of this machine, and the digests of the server and of the libraries beside it, for a server's defaults. Raises `NotItsSettings` where the
    header does not say them, or the server is not the one whose defaults they are."""
    from . import settings_rule as rule
    place = _LINK.fullmatch(str(link_of(model)))
    if place is None:
        raise NotItsSettings(ANOTHER)
    repository, revision, name = place.groups()
    try:
        sampling = gguf.read_gguf_sampling(str(path))
    except (OSError, ValueError):
        raise NotItsSettings(NO_HEADER) from None
    own = _of_the_server(model, kind, programs) if defaults.names_them(model["sampler"]) else None
    plain = rule.name_without_gguf(repository)
    # The rule with this file alone. What its caller knows of the maker is not here, so it can only come to what the header says.
    found = rule.resolve({"file": {"repository": repository, "revision": revision, "path": name, "sha256": sha256, "sampling": sampling, "template": None, "template_from": None},
                          "lineage": [{"repository": repository, "base_model": None, "tags": None}], "upstream": {"revision": None, "generation_config": None, "templates": []},
                          **({"same_owner_name": None} if plain else {}), **({"defaults": {"settings": own["settings"], "source": own["source"]}} if own else {})})["sampler"]
    if found["step"] != step_of(model["sampler"]):
        raise NotItsSettings(NOT_USABLE if not found["step"] else NAMES_USABLE if own else NO_SETTINGS)
    if found["effective"] != rule.as_sent(model["sampler"]["settings"]) or any(sent.get(setting) != value for setting, value in found["effective"].items()):
        raise NotItsSettings(ANOTHER)
    marks = [DEFAULT_MARK if own else MARK, *([TEMPLATE_DEFAULT] if (model.get("thinking") or {}).get("level") == batches.TEMPLATES_OWN else [])]
    return {"rule": rule.RULE, "step": found["step"], "outcome": found["outcome"], "origins": dict(found["origins"]), **({"defaults": dict(own["named"])} if own else {}), "marks": marks}


def title(setup: Mapping[str, Any]) -> str:
    """What `words` stand under."""
    return "Default settings" if (setup.get(FIELD) or {}).get("defaults") else "File's settings"


def words(setup: Mapping[str, Any]) -> Optional[str]:
    """For a reader of a report: whose settings a run was asked with. None for a run that says nothing of it, which is every run under another index."""
    held = setup.get(FIELD)
    if not held:
        return None
    if held.get("defaults"):
        return "the defaults of llama.cpp %s: InferGrade could not establish its maker's settings, and its header names no usable ones. Not a reference run" % held["defaults"]["build"]
    named = [setting for setting, origin in held["origins"].items() if origin != OFF]
    return "%s: the file's own header names them, and InferGrade could not establish its maker's. Every other setting is off. Not a reference run" % ", ".join(named)
