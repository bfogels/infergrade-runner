"""Experimental: the files the capability index run reads beside the package's code, and whether this copy of Runner has them.

A source checkout has every file of the repository, and so has a Runner installed with scripts/install.sh. The desktop
app carries files by name (apps/desktop-runner/src-tauri/tauri.conf.json). So what the run reads is listed here, from the
current index's own definition, and a test holds the app's list to it. All of it is below `paths.runner_root()`, where
the benchmark lane finds its pins and panels. Nothing here runs a benchmark, and nothing here loads the run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import capability_index_definition as definition, public_harness as lane
from .paths import runner_root

SERVERS = "runtime/llama_cpp_native_releases.json"  # where the run reads which llama-server to fetch
LANE = "runtime/public_harness/"
PINS = LANE + "harnesses.json"
# What a benchmark reads beside its panel and the lock file of its tools: a folder, and one file that it always holds.
FOLDERS = {"live_code_bench": ("livecodebench/", "pins.json"), "scicode": ("scicode/", "pins.json")}
AGENT_TASKS = ("agent_tasks/", "terminal-bench-2.1.json")  # for a component that an agent works on


def current() -> str:
    """The current index's definition file."""
    return "runtime/capability_index/%s.json" % definition.CURRENT


def _read(root: Path, name: str) -> Optional[Dict[str, Any]]:
    try:
        found = lane._load(root / name)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def asked(found: Mapping[str, Any], on_request: bool) -> Dict[str, List[str]]:
    """The panels each component can be asked with: in any tier, and with `on_request` also what runs only when it is named."""
    panels: Dict[str, List[str]] = {}
    for tier in found["tiers"].values():
        for component, panel in tier["panels"].items():
            panels.setdefault(component, []).append(panel)
    for component, one in found["on_request"].items() if on_request else ():
        panels.setdefault(component, []).extend([one["panel"]] if "panel" in one else list(one.get("panels", {}).values()))
    return panels


def needed(on_request: bool = True, root: Optional[Path] = None) -> List[str]:
    """Every file the current index's run reads, as a path below Runner's root. A folder ends with a slash.

    With `on_request` False, only what the tiers ask, which is all a job of the experimental worker can ask. A file that
    cannot be read ends its part of the list: a definition that is not there names no panels, and it is in the list itself.
    """
    root = root or runner_root()
    files = [current(), SERVERS, PINS]
    found, pins = _read(root, files[0]), _read(root, PINS)
    if found is None or pins is None:
        return files
    try:
        for component, panels in asked(found, on_request).items():
            spec = found["components"][component]
            files.append(LANE + pins["harnesses"][spec["harness"]]["lock_file"])
            if spec.get("agent"):
                files.append(LANE + AGENT_TASKS[0])
            for panel in panels:
                while panel:  # the first questions of a larger panel need that panel's file too
                    name = LANE + "panels/%s.json" % panel
                    files.append(name)
                    whole = _read(root, name) or {}
                    if whole.get("benchmark") in FOLDERS:
                        files.append(LANE + FOLDERS[whole["benchmark"]][0])
                        files.append(LANE + pins["harnesses"]["evalscope"]["lock_file"])  # a container for the model's programs is built with it
                    panel = whole.get("first_of")
    except (KeyError, TypeError, AttributeError):
        pass  # a definition or a pin file of another shape: the run says what is wrong with it
    return sorted(set(files), key=files.index)


def missing(on_request: bool = True, root: Optional[Path] = None) -> List[str]:
    """What of `needed` this copy of Runner does not have. A folder counts when the file it always holds is there."""
    root = root or runner_root()
    always = {LANE + folder: name for folder, name in (*FOLDERS.values(), AGENT_TASKS)}
    return [name for name in needed(on_request, root) if not (root / name / always[name] if name in always else root / name).is_file()]
