"""Experimental: the files the capability index run reads beside the package's code, and whether this copy of Runner has them.

A source checkout has every file of the repository, and so has a Runner installed with scripts/install.sh. The desktop
app carries files by name (apps/desktop-runner/src-tauri/tauri.conf.json). So what the run reads is listed here, from the
current index's own definition, and a test holds the app's list to it. All of it is below `paths.runner_root()`, where
the benchmark lane finds its pins and panels. Nothing here runs a benchmark, and nothing here loads the run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from . import capability_index_batches as batches, capability_index_definition as definition, llama_cpp_builds, public_harness as lane, llama_cpp_sampler_defaults
from .paths import runner_root

SERVERS = llama_cpp_builds.TABLE  # where the run reads which llama-server to fetch
LANE = "runtime/public_harness/"
PINS = LANE + "harnesses.json"
STYLE = "runtime/capability_index/report.css"  # the look of the report page, which capability_index_html inlines: without it a page is plain
# What a benchmark reads beside its panel and the lock file of its tools: the files of one folder. They are named one by
# one, because the lane takes a sandbox's identity from every file that lies in its folder: a copy of Runner carries
# these, and nothing that happens to lie beside them in somebody's checkout.
FOLDERS = {"live_code_bench": ("livecodebench", ("Dockerfile", "macos.sb", "pins.json", "replay_and_grade.py")),
           "scicode": ("scicode", ("Dockerfile", "compose.yaml", "pins.json", "requirements.in", "requirements.lock.txt", "sitecustomize.py"))}
AGENT_TASKS = ("agent_tasks", ("model-relay.yaml", "network-guard.yaml", "terminal-bench-2.1.json", "terminal-bench-4.1.json"))  # for a component that an agent works on


def of(index: str) -> str:
    """An index's definition file."""
    return "runtime/capability_index/%s.json" % index


def current() -> str:
    """The current index's definition file."""
    return of(definition.CURRENT)


def _read(root: Path, name: str) -> Optional[Dict[str, Any]]:
    try:
        found = lane._load(root / name)
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _folder(folder: str, names: Any) -> List[str]:
    return [LANE + "%s/%s" % (folder, name) for name in names]


def asked(found: Mapping[str, Any], on_request: bool, root: Optional[Path] = None) -> Dict[str, List[str]]:
    """The panels each component can be asked with: in any tier, and with `on_request` also what runs only when it is named
    and the batches of each benchmark after the first, which `run --batch` asks. A job of the worker asks one only where its
    panels are there (`capability_index_job.most_batches`), so a copy of Runner without them still runs the tiers."""
    panels: Dict[str, List[str]] = {}
    root = root or runner_root()
    for tier in found["tiers"].values():
        for component, panel in tier["panels"].items():
            panels.setdefault(component, []).append(panel)
    for component, one in ((found.get("batches") or {}).get("components") or {}).items() if on_request else ():
        total = lane._load(root / (LANE + "panels/%s.json" % one["whole"]))
        while "first_of" in total:  # the first 200 of a larger panel: the count is its own
            total = {**lane._load(root / (LANE + "panels/%s.json" % total["first_of"])), "item_ids": [None] * total["count"]}
        count = batches.bounds(len(total["item_ids"]), one["size"])
        panels.setdefault(component, []).extend([one["first"]] + ["%s-batch-%d-v1" % (one.get("stem") or batches.stem(one["whole"]), number) for number in range(2, len(count) + 1)])
    for component, one in found["on_request"].items() if on_request else ():
        panels.setdefault(component, []).extend([one["panel"]] if "panel" in one else list(one.get("panels", {}).values()))
    return panels


def needed(on_request: bool = True, root: Optional[Path] = None) -> List[str]:
    """Every file that a run reads, as a path below Runner's root: of the current index, and with `on_request` also of the one beside it, which a job can name, and of the
    last candidate, which a person can still name.

    With `on_request` False, only what the current index's tiers ask, which a copy of Runner must have to offer the index as a job. A file that
    cannot be read ends its part of the list: a definition that is not there names no panels, and it is in the list itself.
    """
    root = root or runner_root()
    files = [current(), SERVERS, PINS]
    found, pins = _read(root, files[0]), _read(root, PINS)
    if found is None or pins is None:
        return files + [STYLE]
    files.append(STYLE)
    beside = [name for name in (*definition.frozen(), definition.LAST_CANDIDATE) if name != definition.CURRENT] if on_request else []
    files += [of(name) for name in beside]
    others = [one for one in (_read(root, of(name)) for name in beside) if one]
    files += [llama_cpp_sampler_defaults.FILE] if any(definition.without_a_maker(one) for one in others) else []  # with which a file is asked that names no settings either
    for one in (found, *others):
        _add(files, one, pins, on_request, root)
    return list(dict.fromkeys(files))


def _add(files: List[str], found: Mapping[str, Any], pins: Mapping[str, Any], on_request: bool, root: Path) -> None:
    """Put into `files` what the benchmarks of this definition read."""
    try:
        for component, panels in asked(found, on_request, root).items():
            spec = found["components"][component]
            files.append(LANE + pins["harnesses"][spec["harness"]]["lock_file"])
            if spec.get("agent"):  # its tasks are named in the task list, and a tier's word for them (terminal-bench-2.1:sample_30) is no panel file
                files += _folder(*AGENT_TASKS)
                continue
            for panel in panels:
                while panel and LANE + "panels/%s.json" % panel not in files:  # the first questions of a larger panel need that panel's file too
                    files.append(LANE + "panels/%s.json" % panel)
                    whole = _read(root, files[-1]) or {}
                    if whole.get("benchmark") in FOLDERS:
                        files += _folder(*FOLDERS[whole["benchmark"]])
                    panel = whole.get("first_of")
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        pass  # a definition or a pin file of another shape, or a panel that is not there: the run says what is wrong with it


def missing(on_request: bool = True, root: Optional[Path] = None) -> List[str]:
    """What of `needed` this copy of Runner does not have."""
    root = root or runner_root()
    return [name for name in needed(on_request, root) if not (root / name).is_file()]
