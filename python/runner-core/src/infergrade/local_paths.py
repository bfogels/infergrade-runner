"""What an uploaded result may say of the folders on this machine.

A result on disk names its files by their path, and such a path usually holds the name of the user's account. The Hub cannot
open any of them. So the copy that is sent names a file of the run by its place in the run folder and any other file by its
name alone, and does not name any other folder. The files on disk are not changed.
"""
import os
import re
from typing import Any, Optional

from infergrade.artifact_address import WITHHELD

_REMOTE = re.compile(r"(?i)\s*(?:https?|hf)://")
_WHOLE_PATH = re.compile(r"(?i)[/\\~.]|[a-z]:[/\\]|file:")
_REPOSITORY = re.compile(r"[\w.@:+-]+/[\w.@:+-]+")
_WEIGHTS = re.compile(r"(?i)\.(?:gguf|ggml|safetensors|bin|pt|pth)$")
_MODEL = {"upstream_model_ref", "model_source_repo"}
# Files that only a run writes (capabilities.py). Nothing else is looked for in a run folder that was moved after the run.
_EVIDENCE = {"benchmark_dir", "cases_path", "predictions_path", "raw_path", "summary_path", "capability_run_path", "capability_summary_path"}
_IN_THE_RUN = re.compile(r"(?:.*[/\\])?(artifacts[/\\]capability[/\\].+)", re.S)
# An address inside a text, which stays as it is. A file's address is a local path.
_ADDRESS = re.compile(r"(?i)((?<![\w+.-])(?!file:)[a-z][a-z0-9+.-]*://[^\s'\"<>,;]+)")
# An account's folder inside a sentence or an option. Its name can hold spaces, which counts where a separator or a quote ends it.
_ACCOUNT = re.compile(r"(?i)(?<![\w.-])(?:[a-z]:)?[/\\]+(?:Users|home)[/\\]+(?!Shared(?:[/\\\s'\",;:)]|$))"
                      r"(?:(?:[^/\\'\"\n,;:)]|'(?=\w))+(?=[/\\'\"])|[^/\\\s'\",;:)]+)")


def _name(path: str) -> str:
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def _is_local_model(reference: str) -> bool:
    """Whether a model is named by a path. `owner/name` is a repository, unless it ends like a file of weights."""
    if _REMOTE.match(reference) or not re.search(r"[/\\]", reference):
        return False
    return bool(_WHOLE_PATH.match(reference) or _WEIGHTS.search(reference) or not _REPOSITORY.fullmatch(reference))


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
    """A copy without the folders of this machine. An address (`hf://`, `https://`) and a name that is no path stay as they are."""
    home = os.path.expanduser("~")
    own_home = re.compile(r"(?<![\w.-])%s(?![\w.-])" % re.escape(home)) if len(home) > 1 else None
    repositories = set()

    def models(item: Any) -> None:
        for name, inner in item.items() if isinstance(item, dict) else enumerate(item) if isinstance(item, (list, tuple)) else ():
            if name in _MODEL and isinstance(inner, str) and not _is_local_model(inner):
                repositories.add(inner)
            models(inner)

    def text(item: str) -> str:
        parts = _ADDRESS.split(item)
        for at in range(0, len(parts), 2):
            parts[at] = _ACCOUNT.sub("~", own_home.sub("~", parts[at]) if own_home else parts[at])
        return "".join(parts)

    def walk(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            sent = {name: walk(inner, str(name)) for name, inner in item.items()}
            model = (item.get("checkpoint") or {}).get("upstream_model_ref") if isinstance(item.get("checkpoint"), dict) else None
            family = sent.get("model_family")
            if isinstance(model, str) and _is_local_model(model) and isinstance(family, dict):
                folders = re.split(r"[/\\]", model.rstrip("/\\"))[:-1]
                if family.get("publisher") in folders:  # ontology.py takes the folder of the model for its publisher
                    sent["model_family"] = {**family, "publisher": None}
            return sent
        if isinstance(item, list):
            return [walk(inner, key) for inner in item]
        if not isinstance(item, str) or not item:
            return item
        shown = _shown(key, item, run_folder, repositories)
        return text(item) if shown is None else shown
    models(value)
    return walk(value, "")
