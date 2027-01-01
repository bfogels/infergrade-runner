"""What an uploaded result may say of the folders on this machine.

A result on disk names its files by their whole path, and such a path usually holds the name of the user's account. The Hub
cannot open any of them. So the copy that is sent names a file of the run by its place in the run folder, and any other file
by its name alone. The files on disk are not changed.
"""
import os
import re
from typing import Any

_WHOLE_PATH = re.compile(r"(?i)[/\\~]|[a-z]:[/\\]|file:")
_IN_THE_RUN = re.compile(r"[/\\](artifacts[/\\]capability[/\\].+)", re.S)
# An account's folder inside a sentence or an option. What stands behind a word is part of a web address and stays.
_ACCOUNT = re.compile(r"(?i)(?<![\w.-])(?:[a-z]:)?[/\\]+(?:Users|home)[/\\]+(?!Shared\b)[^/\\\s'\",;:)]+")


def _names_a_file(key: str) -> bool:
    return key in ("path", "artifact_uri", "run_config_source") or key.endswith(("_path", "_dir"))


def _short(path: str, run_folder: str) -> str:
    for folder in {os.path.abspath(run_folder), os.path.realpath(run_folder)}:
        if path.startswith(folder + os.sep):
            return path[len(folder) + 1:].replace(os.sep, "/")
    inside = _IN_THE_RUN.search(path)  # the run folder was moved or renamed after the run
    if inside:
        return inside.group(1).replace("\\", "/")
    return re.split(r"[/\\]", path.rstrip("/\\"))[-1]


def without_local_folders(value: Any, run_folder: str) -> Any:
    """A copy without the folders of this machine. An address (`hf://`, `https://`) and a name that is no path stay as they are."""
    home = os.path.expanduser("~")
    own_home = re.compile(r"(?<![\w.-])%s(?![\w.-])" % re.escape(home)) if len(home) > 1 else None

    def walk(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            return {name: walk(inner, str(name)) for name, inner in item.items()}
        if isinstance(item, list):
            return [walk(inner, key) for inner in item]
        if not isinstance(item, str):
            return item
        if _names_a_file(key) and _WHOLE_PATH.match(item):
            return _short(item, run_folder)
        if own_home:
            item = own_home.sub("~", item)
        return _ACCOUNT.sub("~", item)
    return walk(value, "")
