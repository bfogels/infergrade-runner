"""What an uploaded result may say of the folders on this machine.

A result on disk names its files by their path, and such a path usually holds the name of the user's account. The Hub cannot
open any of them. So the copy that is sent names a file of the run by its place in the run folder and any other file by its
name alone, and does not name any other folder. The files on disk are not changed.

What a job or this machine reports in words (an error, a log line, a readiness check) gets the same treatment in
`report_without_local_folders`.
"""
import os
import re
from contextlib import suppress
from typing import Any, Optional

from infergrade.artifact_address import WITHHELD
from infergrade.artifacts import default_artifact_cache_dir
from infergrade.ontology import _infer_family_name
from infergrade.paths import runner_root
from infergrade.shown_backend_flags import shown_backend_flags
from infergrade.utils import slugify

_REMOTE = re.compile(r"(?i)\s*(?:https?|hf)://")
_WHOLE_PATH = re.compile(r"(?i)[/\\~.]|[a-z]:[/\\]|file:")
_REPOSITORY = re.compile(r"[\w.@:+-]+/[\w.@:+-]+")
_WEIGHTS = re.compile(r"(?i)\.(?:gguf|ggml|safetensors|bin|pt|pth)$")
_MODEL = {"upstream_model_ref", "model_source_repo"}
_WEIGHTS_FILE = {"artifact_uri", "artifact_filename", "quant_label"}
_FAMILY = {"family_name", "model_family"}
# An id of ontology.py (`ckpt_<name>_<digest>`) or a tokenizer's id of runner.py. Both hold the name that they were made from.
_ID = re.compile(r"((?:fam|ckpt|art|subj)_)(.+)(_[0-9a-f]{10})|()(.+)(_default)")
# Files that only a run writes (capabilities.py). Nothing else is looked for in a run folder that was moved after the run.
_EVIDENCE = {"benchmark_dir", "cases_path", "predictions_path", "raw_path", "summary_path", "capability_run_path", "capability_summary_path"}
_IN_THE_RUN = re.compile(r"(?:.*[/\\])?(artifacts[/\\]capability[/\\].+)", re.S)
# An address inside a text, which stays as it is. A file's address is a local path.
_ADDRESS = re.compile(r"(?i)((?<![\w+.-])(?!file:)[a-z][a-z0-9+.-]*://[^\s'\"<>,;]+)")
# An account's folder inside a sentence or an option. Its name can hold spaces, which counts where a separator or a quote ends it.
_ACCOUNT = re.compile(r"(?i)(?<![\w.-])(?:[a-z]:)?[/\\]+(?:Users|home)[/\\]+(?!Shared(?:[/\\\s'\",;:)]|$))"
                      r"(?:(?:[^/\\'\"\n,;:)]|'(?=\w))+(?=[/\\'\"])|[^/\\\s'\",;:)]+)")

# A path inside a text. The Hub's own paths stay, because it tells some failures apart by them.
_START = r"(?!/(?:v1|api)/)(?:~|[a-z]:)?[/\\]"
_QUOTED_PATH = re.compile(r"(?i)(['\"`])(%s[^\n]*?)\1" % _START)
# A drive's name can hold spaces, as an account's can.
_DRIVE = re.compile(r"(?i)(?<![\w.~/\\-])/Volumes/[^/'\"\n,;:)]+(?=/)")
# Without quotes a path ends at a space, unless the next word goes on with a separator ("/srv/My models/x").
_PART = r"[^\s/\\'\"`,;:()<>|]+"
_BARE_PATH = re.compile(r"(?i)(?<![\w.~/\\-])(?!/(?:v1|api)/)(?:~|(?:[a-z]:)?[/\\]+%(part)s)(?:[/\\]+%(part)s)+"
                        r"(?:(?<!\.\w{2})(?<!\.\w{3})(?<!\.\w{4}) %(part)s(?:[/\\]+%(part)s)+)?[/\\]*" % {"part": _PART})


def _name(path: str) -> str:
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def _is_local_model(reference: str) -> bool:
    """Whether a model is named by a path. `owner/name` is a repository, unless it ends like a file of weights."""
    if _REMOTE.match(reference) or not re.search(r"[/\\]", reference):
        return False
    return bool(_WHOLE_PATH.match(reference) or _WEIGHTS.search(reference) or not _REPOSITORY.fullmatch(reference))


def _copied_name(reference: str) -> Optional[str]:
    """What a record takes for the name of this model or file, if that still holds folders: runner.py and ontology.py cut a
    path at `/` only, and so does `basename` where the run was not on Windows."""
    copied = reference.strip("/").split("/")[-1]
    return copied if "\\" in copied and _name(copied) and not _REMOTE.match(reference) else None


def _place_in_run(path: str, run_folder: str) -> Optional[str]:
    """Where a file lies in the run folder, also if the run was started with a relative folder. None for a file outside."""
    whole = os.path.normpath(os.path.abspath(path))
    for folder in (os.path.abspath(run_folder), os.path.realpath(run_folder)):
        if whole.startswith(folder + os.sep):
            return whole[len(folder) + 1:].replace(os.sep, "/")
    return None


def _shown(key: str, value: str, run_folder: str, repositories: set) -> Optional[str]:
    """What is sent for a field that names a file, a folder or a model. None if this is no such field."""
    if key == "artifact_uri":  # without a file of its own, the model is the artifact
        return value if _REMOTE.match(value) or value in repositories else _name(value)
    if key in _MODEL:
        return _name(value) if _is_local_model(value) else value
    if key == "run_config_source":
        return value if _REMOTE.match(value) else _name(value)
    if key == "relative_path" or not (key == "path" or key.endswith(("_path", "_dir"))):
        return None  # a runtime receipt's `relative_path` is free of folders, and digests cover it
    if key.endswith("cache_dir"):
        return WITHHELD
    place = _place_in_run(value, run_folder)
    if place is None and key in _EVIDENCE:
        moved = _IN_THE_RUN.fullmatch(value)
        place = moved and moved.group(1).replace("\\", "/")
    return place or (WITHHELD if key.endswith("_dir") else _name(value))


def without_local_folders(value: Any, run_folder: str) -> Any:
    """A copy without the folders of this machine, and without the private values of backend options. An address (`hf://`, `https://`) and a name that is no path stay as they are."""
    home = os.path.expanduser("~")
    own_home = re.compile(r"(?<![\w.-])%s(?![\w.-])" % re.escape(home)) if len(home) > 1 else None
    repositories = set()
    names, families = {}, {}  # a name with folders in it, and the same without

    def models(item: Any) -> None:
        for name, inner in item.items() if isinstance(item, dict) else enumerate(item) if isinstance(item, (list, tuple)) else ():
            if name in _MODEL and isinstance(inner, str) and not _is_local_model(inner):
                repositories.add(inner)
            copied = _copied_name(inner) if name in _MODEL | _WEIGHTS_FILE and isinstance(inner, str) else None
            if copied:
                names[copied] = _name(copied)
                if name in _MODEL:
                    families[_infer_family_name(copied)] = _infer_family_name(_name(copied))
            models(inner)

    def text(item: str) -> str:
        parts = _ADDRESS.split(item)
        for at in range(0, len(parts), 2):
            for copied in sorted(names, key=len, reverse=True):
                parts[at] = parts[at].replace(copied, names[copied]).replace(copied.lower(), names[copied].lower())
            parts[at] = _ACCOUNT.sub("~", own_home.sub("~", parts[at]) if own_home else parts[at])
        return "".join(parts)

    def without_folders_in_id(item: str) -> str:
        made = _ID.fullmatch(item)
        if not made:
            return item
        before, label, after = [part for part in made.groups() if part is not None]
        return before + labels.get(label, label) + after

    def walk(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            sent = {name: walk(inner, str(name)) for name, inner in item.items()}
            model = (item.get("checkpoint") or {}).get("upstream_model_ref") if isinstance(item.get("checkpoint"), dict) else None
            family = item.get("model_family")  # as recorded: in `sent`, an account's folder may already be cut out of it
            if isinstance(model, str) and _is_local_model(model) and isinstance(family, dict):
                folders = re.split(r"[/\\]", model.rstrip("/\\"))[:-1]
                if family.get("publisher") in folders + model.split("/"):  # ontology.py takes the folder of the model for its publisher
                    sent["model_family"] = {**sent["model_family"], "publisher": None}
            return sent
        if isinstance(item, list) and key == "backend_flags":
            return shown_backend_flags(item)  # `backend_flags_hash` stays, so that runs with other values are still told apart
        if isinstance(item, list):
            return [walk(inner, key) for inner in item]
        if not isinstance(item, str) or not item:
            return item
        if key in _FAMILY and item in families:
            return families[item]
        shown = _shown(key, item, run_folder, repositories)
        return without_folders_in_id(text(item)) if shown is None else shown
    models(value)
    labels = {slugify(copied): slugify(plain) for copied, plain in {**families, **names}.items()}
    return walk(value, "")


def folders_of(request: Any) -> dict:
    """The folders and files of this machine that a job's request names, each with what is sent in its place and whether that
    also holds for the start of a longer path."""
    places, own = {}, str(runner_root())
    folders = [getattr(request, "output_dir", None), getattr(request, "quant_artifact_cache_dir", None) or default_artifact_cache_dir()]
    for folder in folders:
        places[folder] = WITHHELD
    for field in ("model", "quant_artifact_filename"):
        value = getattr(request, field, None)
        if isinstance(value, str) and _is_local_model(value):
            places[value] = _name(value)
    for field in ("quant_artifact", "quant_artifact_resolved_path", "run_config_source",
                  "llama_cpp_cli_path", "llama_cpp_server_path", "llama_cpp_perplexity_path"):
        # Runner opens each of these as a file unless it is an address, also where it looks like a repository (`folder/name`).
        value = getattr(request, field, None)
        if isinstance(value, str) and not _REMOTE.match(value) and value != getattr(request, "model", None):
            places[value] = _name(value)
    known = {}
    for path, shown in places.items():
        if isinstance(path, str) and shown:
            forms = [path]
            with suppress(OSError, ValueError):  # a name that this system cannot look up must not keep a failure from being reported
                whole = os.path.expanduser(path)
                forms += [whole, os.path.abspath(whole), os.path.realpath(whole)]
            known.update({form: (shown, True) for form in forms if re.search(r"[/\\]", form.strip("/\\.~"))})
            # A check makes the folders above these two as well, and names the one that failed. A longer path that starts with one
            # is cut to its last name below, except in Runner's own folder, where the rest would stay.
            for form in forms[2:] if path in folders else ():
                above = os.path.dirname(form)
                while above != os.path.dirname(above):
                    known.setdefault(above, (WITHHELD, above.startswith(own + os.sep)))
                    above = os.path.dirname(above)
    # Python writes a path in an error as `repr` does: with each backslash doubled, and a tab or another such sign as `\t`.
    return {**{repr(path)[1:-1]: sent for path, sent in known.items()}, **known}


def report_without_local_folders(value: Any, known: Optional[dict] = None) -> Any:
    """A copy of a message, or of a record of messages and checks, that names files of this machine by their name alone.

    `known` is from `folders_of`: it finds a relative path, or one with spaces, that the words around it do not show.
    """
    own = str(runner_root())  # a suggested command names files of Runner, and works from Runner's folder as well
    places = [(path, re.compile(r"(?<![\w.~/\\-])%s(?![\w-]%s)" % (re.escape(path), "" if also_start else r"|[/\\]+[^\s/\\]")), shown)
              for path, (shown, also_start) in sorted((known or {}).items(), key=lambda item: len(item[0]), reverse=True)]

    def text(item: str) -> str:
        parts = _ADDRESS.split(item)
        for at in range(0, len(parts), 2):
            said = parts[at]
            for path, pattern, shown in places:
                if path != own:
                    said = pattern.sub(lambda _found, shown=shown: shown, said)
            said = re.sub(r"(?<![\w.~/\\-])%s(?:[/\\]+(?=\w)|(?![\w-]))" % re.escape(own),
                          lambda found: "" if found.group()[-1] in "/\\" else ".", said)
            said = _QUOTED_PATH.sub(lambda found: found.group(1) + _name(found.group(2)) + found.group(1), said)
            said = _DRIVE.sub("/Volumes/drive", _ACCOUNT.sub("~", said))
            parts[at] = _BARE_PATH.sub(lambda found: _name(found.group()), said)
        return "".join(parts)

    def walk(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            return {name: walk(inner, "path" if key == "binaries" else str(name)) for name, inner in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(inner, key) for inner in item]
        if not isinstance(item, str) or not item:
            return item
        if key.endswith("_dir"):
            return WITHHELD
        if key in ("path", "requested") or key.endswith("_path"):
            return next((shown for _path, pattern, shown in places if pattern.fullmatch(item)), None) or _name(item)
        return text(item)
    return walk(value, "")
