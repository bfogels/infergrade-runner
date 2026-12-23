#!/usr/bin/env python3
"""One supervised Spark preparation. Only provision uses the network. Never starts inference."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import zipfile

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import ifbench_pilot as pilot
from ifbench_pilot import lane, pins, require

BASE = Path.home() / "infergrade-4090"
SPARK = pins.MODELS["small"]


def punkt_pin():
    # Ai2 instructions_util checks tokenizers/punkt separately from punkt_tab on import.
    manifest = pilot.ROOT / "runtime/native_ifeval_bundle.json"
    require(pilot.sha(manifest) == "8416331ef3b540c7dde4adbf3137de6d680857f8a07c3d0be9331533e6783a81",
            "NLTK archive manifest changed")
    return next(a for a in pilot.read(manifest)["nltk_archives"] if a["filename"] == "punkt.zip")


def verify_tools(cache: Path):
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    home = lane.harness_home(spec, cache)
    require(home.resolve() == home, "linked harness")
    lane.verify_prepared(home, spec)
    pilot.dataset(home)
    pin = punkt_pin()
    for item in [*spec["nltk_data"], {"path": "tokenizers/punkt", "sha256": pin["sha256"]}]:
        resource = home / "nltk_data" / item["path"]
        archive = resource.with_suffix(".zip")
        require(resource.is_dir() and archive.resolve() == archive and pilot.sha(archive) == item["sha256"],
                "missing or changed NLTK resource")
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                if not member.is_dir():
                    path = archive.parent / member.filename
                    require(path.resolve() == path and path.read_bytes() == bundle.read(member),
                            "changed extracted NLTK data")


def install_tools(cache: Path):
    pin = punkt_pin()
    home = lane.prepare(cache, name="evalscope")
    target = home / "nltk_data/tokenizers/punkt.zip"
    target.write_bytes(lane._download(pin["url"], pin["sha256"], pin["size_bytes"]))
    with zipfile.ZipFile(target) as bundle:
        bundle.extractall(target.parent)  # pinned bytes from the same nltk_data revision
    verify_tools(cache)


def provision(cache: Path):
    """One fresh installation, with separate wall limits. Package traffic is not byte capped."""
    require(sys.platform == "linux", "provision requires Linux")
    cache.mkdir(mode=0o700, exist_ok=True)
    require(not any(cache.iterdir()), "preserve existing cache for review, use verify if complete")
    free = pins.LIMITS["free_disk_gb"]["tools"] * 10**9 + SPARK["size_bytes"] + pilot.DISK
    require(shutil.disk_usage(cache).free > free, "insufficient free space for tools, Spark and pilot")
    (cache / "assets").mkdir(mode=0o700)
    # Keep package manager state out of the operator's home. The harness strips PIP_* and UV_*.
    # Preserve the original absolute uv/python3.12 launcher directory even after HOME changes.
    paths = [part for part in os.get_exec_path() if os.path.isabs(part)]
    paths.append(str(Path.home() / ".local/bin"))
    env = {"HOME": str(cache), "XDG_CACHE_HOME": str(cache / ".cache"), "PATH": os.pathsep.join(paths),
           "TMPDIR": str(cache)}
    for label, limit, action in (
        ("EvalScope", "tools_seconds", "p.install_tools(cache)"),
        ("Spark", "model_download_seconds", "p.pins.fetch_model(cache, 'small', 'cuda', None)"),
    ):
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                "import ifbench_prepare as p; cache=Path(sys.argv[2]); " + action)
        print("Preparing " + label, file=sys.stderr)
        cmd = [sys.executable, "-I", "-B", "-S", "-c", code, str(SCRIPTS), str(cache)]
        # Runner's pipe leash also cleans up the process group if the supervisor dies.
        with lane.leashed(cmd, env, cache / "prepare.log", cache) as process:
            try:
                rc = process.wait(timeout=pins.LIMITS[limit])
            except subprocess.TimeoutExpired:
                raise pilot.Refused(label + " preparation timed out, preserve private prepare.log") from None
            require(rc == 0, label + " preparation failed, inspect private prepare.log")


def check(packet_dir: Path, cache: Path, command="verify"):
    require(command in ("inspect", "verify", "provision"), "unknown preparation command")
    folder = packet_dir.resolve(strict=True)
    require(not cache.is_symlink(), "linked cache")
    cache = cache.resolve()
    for other in (folder, lane.default_cache(), Path.home() / ".cache/infergrade/harness", pilot.ROOT):
        require(cache != other and cache not in other.parents and other not in cache.parents,
                "use a dedicated cache separate from Packet A, Runner and shared caches")
    if cache.exists():
        require(cache.is_dir() and not cache.stat().st_mode & 0o077 and cache.stat().st_uid == os.getuid(),
                "private user-owned cache required")
    archive = folder / "packet-a.tar.gz"
    require(archive.is_file() and not archive.is_symlink(), "expected original packet-a.tar.gz")
    runtime = pilot.prerequisite(archive)
    tree = folder / "assets" / pilot.packet.RUNTIMES["cuda"]
    found = list(tree.rglob("llama-server"))
    require(len(found) == 1 and found[0].is_file() and found[0].resolve() == found[0]
            and os.access(found[0], os.X_OK), "expected one original executable CUDA llama-server")
    binary = found[0]
    require(pilot.sha(binary) == runtime["binary"] and lane._libraries_digest(binary) == runtime["libraries"],
            "Packet A runtime or adjacent libraries changed")
    require(lane._resources() == pilot.ROOT / "runtime/public_harness" and
            pilot.sha(lane._resources() / "harnesses.json") == pilot.MANIFEST_SHA, "harness pins changed")
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    require(pilot.sha(lane._resources() / spec["lock_file"]) == spec["lock_sha256"], "harness lock changed")
    punkt_pin()
    models = cache / "assets"
    pilot.request(0, runtime, binary, models)
    if command == "provision":
        provision(cache)
    if command != "inspect":
        verify_tools(cache)
        model = models / SPARK["file"]
        require(model.is_file() and model.resolve() == model and model.stat().st_size == SPARK["size_bytes"]
                and pilot.sha(model) == SPARK["sha256"], "missing or changed Spark GGUF")
    return dict(packet=str(archive), binary=str(binary), cache=str(cache), models=str(models),
                status="inspected" if command == "inspect" else "verified")


def interrupted(signum, frame):
    raise pilot.Refused("interrupted preparation, preserve cache for review")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "provision", "verify"))
    parser.add_argument("--packet-dir", type=Path, default=BASE / "packet-a")
    parser.add_argument("--cache", type=Path, default=BASE / "spark-cache")
    args = parser.parse_args(argv)
    try:
        with contextlib.ExitStack() as cleanup:
            if args.command == "provision" and sys.platform == "linux":
                for signum in (signal.SIGHUP, signal.SIGTERM):
                    cleanup.callback(signal.signal, signum, signal.signal(signum, interrupted))
            print(json.dumps(check(args.packet_dir, args.cache, args.command)))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, zipfile.BadZipFile) as exc:
        print("Preparation refused:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
