"""Experimental: write one setup for the experimental worker, so that nobody types digests by hand.

A setup says which model file and which llama-server a name stands for. It stays on this machine.
`--check` says which setups and which prepared benchmarks can be used now.
This starts no server and sends nothing. See docs/experimental_worker.md.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Optional

from . import experimental_jobs as jobs, public_harness as lane
from .atomic_json import write_json_atomic
from .process_locks import file_lock

_UNREAD = "0" * 64


def _is_gguf(path: Path) -> bool:
    if not path.is_file():  # a named pipe would wait for a writer
        return False
    try:
        with path.open("rb") as handle:
            return handle.read(4) == b"GGUF"
    except OSError:
        return False


def _file_problem(model: Path, server: Path) -> Optional[str]:
    if not _is_gguf(model):
        return "the model file is not a GGUF file that can be read"
    if not server.is_file() or not os.access(server, os.X_OK):
        return "the llama-server path is not a program that can be run"
    return None


def _digest_of(path: Path, what: str) -> str:
    """SHA-256 of a file that nothing changes while it is read. A download that has paused is not noticed."""
    def state() -> Any:
        found = path.stat()
        return found.st_size, found.st_mtime_ns, found.st_ino
    before = state()
    digest = lane._sha256_file(path)
    if state() != before:
        raise jobs.JobError("the %s changed while it was read; try again when nothing writes to it" % what)
    return digest


def _checked(setups: Dict[str, Any]) -> None:
    for setup in setups.values():
        lane.validate_request({"request_version": lane.REQUEST_VERSION, "panel": "ifbench-30-v1", "protocol": "paired_v1", **setup,
                               "limits": {"output_tokens_per_item": 1, "total_output_tokens": 1, "wall_seconds": 10, "request_timeout_seconds": 5}})


def _saved(file: Path) -> Dict[str, Any]:
    if file.exists() and not file.is_file():
        raise jobs.JobError("the setup file is not a regular file")
    return jobs.load_setups(file) if file.exists() else {}


def write(file: Path, name: str, *, model: Path, server: Path, context_tokens: int, gpu_layers: int, label: Optional[str], replace: bool,
          say: Callable[[str], None] = lambda line: None) -> Dict[str, Any]:
    """Add one setup to the file, or change it if `replace`. The other setups stay as they are."""
    if not jobs._NAME.fullmatch(name):
        raise jobs.JobError("a setup name uses up to 64 lowercase letters, digits, dots, dashes and underscores, and starts with a letter or digit")
    # Absolute, because the worker may start in another folder. Links keep their names, which can say more than their targets'.
    # A ".." stays too: behind a link it leads elsewhere than the text suggests, and only the system knows where.
    model, server = model.absolute(), server.absolute()
    file = file.resolve()  # a linked setup file is changed where it really is, and the link stays
    problem = _file_problem(model, server)
    if problem:
        raise jobs.JobError(problem)
    setup = {"model": {"label": name if label is None else label, "path": str(model), "sha256": _UNREAD},
             "server": {"mode": "managed", "binary": str(server), "binary_sha256": _UNREAD, "context_tokens": context_tokens, "gpu_layers": gpu_layers}}
    _checked({name: setup})  # before a large file is read
    file.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(file.with_name(file.name + ".lock"), blocking=False, busy_message="another command is changing this setup file"):
        setups = _saved(file)
        if name in setups and not replace:
            raise jobs.JobError("this file already has a setup named %s; use --replace to change it" % name)
        say("Reading the model file to record its SHA-256. This can take a minute.")
        setup["model"]["sha256"] = _digest_of(model, "model file")
        setup["server"]["binary_sha256"] = _digest_of(server, "llama-server program")
        write_json_atomic(str(file), {"setups": {**setups, name: setup}}, durable=True)
    return setup


def check(file: Path, cache: Path) -> Dict[str, Dict[str, Optional[str]]]:
    """Every setup and every benchmark that this copy of Runner can prepare: None if usable now, or the reason why not.

    It uses no network and names no path. It does not compare the digests of the model and the server. Each job does that.
    """
    benchmarks: Dict[str, Optional[str]] = {}
    pins = lane.load_pins()
    for name in ("aiperf", "evalscope", "inspect"):
        spec = lane.harness_pins(pins, name)
        if not (lane._resources() / spec["lock_file"]).is_file():
            continue  # the desktop app does not carry this benchmark
        try:
            lane.verify_prepared(lane.harness_home(spec, cache), spec)
            benchmarks[name] = None
        except lane.HarnessError as error:
            benchmarks[name] = str(error)
    return {"setups": {name: _file_problem(Path(setup["model"]["path"]), Path(setup["server"]["binary"])) if setup["server"]["mode"] == "managed" else None
                       for name, setup in sorted(_saved(file).items())}, "benchmarks": benchmarks}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("name", nargs="?", help="The only part of a setup that the Hub learns, for example gemma-q4.")
    parser.add_argument("--setups", required=True, help="The file that `experimental-worker --setups` reads. Created if it is missing.")
    parser.add_argument("--check", action="store_true", help="Write nothing. Say which setups and which prepared benchmarks can be used now.")
    parser.add_argument("--model-file", help="One complete GGUF file.")
    parser.add_argument("--llama-server-path")
    parser.add_argument("--context-tokens", type=int, help="Context size of the server.")
    parser.add_argument("--gpu-layers", type=int, default=99, help="Layers on the graphics card. Default: 99, which means all. 0 uses the processor only.")
    parser.add_argument("--label", help="Model label in reports, which the Hub receives. Default: the setup name.")
    parser.add_argument("--replace", action="store_true", help="Change a setup that is already in the file.")


def command(args: argparse.Namespace) -> int:
    needed = (args.name, args.model_file, args.llama_server_path, args.context_tokens)
    try:
        file = Path(args.setups).expanduser().resolve()
        if args.check:
            if args.replace or args.label is not None or any(value is not None for value in needed):
                raise jobs.JobError("--check goes with --setups only")
            found = check(file, lane.default_cache())
            print(json.dumps(found, indent=2))
            return 0 if found["setups"] and not any(problem for part in found.values() for problem in part.values()) else 3
        if any(value is None for value in needed):
            raise jobs.JobError("a setup needs a name, --model-file, --llama-server-path and --context-tokens")
        setup = write(file, args.name, model=Path(args.model_file).expanduser(), server=Path(args.llama_server_path).expanduser(),
                      context_tokens=args.context_tokens, gpu_layers=args.gpu_layers, label=args.label, replace=args.replace,
                      say=lambda line: print(line, file=sys.stderr, flush=True))
    except (RuntimeError, OSError) as error:
        print("error: %s" % error, file=sys.stderr)
        return 2
    print(json.dumps({"setup": args.name, "setups_file": str(file), **setup}, indent=2))
    return 0
