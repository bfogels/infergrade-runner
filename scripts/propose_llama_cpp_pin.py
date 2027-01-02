#!/usr/bin/env python3
"""Move the capability index's llama.cpp build to another upstream release: write its entry in runtime/llama_cpp_index_builds.json.

  python3 scripts/propose_llama_cpp_pin.py b13714
  python3 scripts/propose_llama_cpp_pin.py b13714        # again, once the Linux archives are published: adds them

Downloads what the table pins, computes every size and SHA-256 from the files themselves, compares them with GitHub's own digests, adds the
digests of the programs inside that a report names, makes the build the current one, keeps the builds before it, and prints the checks that must follow. Nothing that it downloads is unpacked or run.
It qualifies nothing. When the pin may move at all is in docs/contributing/runtime-updates.md.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
from typing import Any, Callable, Dict, List, Optional
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import llama_cpp_builds  # noqa: E402
TABLE = ROOT / "runtime/llama_cpp_index_builds.json"
API, SITE = "https://api.github.com/repos/", "https://github.com/"
UPSTREAM, OURS = "ggml-org/llama.cpp", "bfogels/infergrade-runner"
LINUX = ("cuda", "cpu")  # InferGrade's own builds of the same source, because upstream's CUDA build needs Ubuntu 24.04
OLD_ENOUGH_DAYS = 3


class PinError(RuntimeError):
    """The message is for the person at the terminal."""


def _open(url: str) -> Any:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "InferGrade-Runtime-Intake/1"}), timeout=60)


def read_json(url: str) -> Any:
    with _open(url) as response:
        return json.loads(response.read(16 << 20))


def download(url: str, target: Path) -> None:
    with _open(url) as response, target.open("wb") as handle:
        for block in iter(lambda: response.read(1 << 20), b""):
            handle.write(block)


def measured(url: str, folder: Path, fetch: Callable[[str, Path], None], published: Optional[str] = None) -> Dict[str, Any]:
    """The pin of one file from its own bytes. `published` is the digest that GitHub names for it, and has to be the same."""
    path = folder / url.rsplit("/", 1)[1]
    fetch(url, path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if published is not None and published != "sha256:" + digest.hexdigest():
        raise PinError("%s is not the file whose digest GitHub publishes" % path.name)
    return {"url": url, "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def archive(release: Dict[str, Any], name: str, folder: Path, fetch: Callable[[str, Path], None]) -> Dict[str, Any]:
    asset = next((one for one in release["assets"] if one["name"] == name), None)
    if asset is None:
        raise PinError("%s has no %s. Take another release" % (release["tag_name"], name))
    if not asset.get("digest"):
        raise PinError("GitHub publishes no digest for %s" % name)
    pin = measured(asset["browser_download_url"], folder, fetch, asset["digest"])
    return {**pin, **llama_cpp_builds.programs_in(folder / name)}


def entry(tag: str, folder: Path, read: Callable[[str], Any] = read_json, fetch: Callable[[str, Path], None] = download) -> Dict[str, Any]:
    """The table's entry for this release. A Linux archive that is not published yet is left out."""
    if not re.fullmatch(r"b\d+", tag):
        raise PinError("name a build, such as b13714. A vX.Y.Z release names its build in nightly-tag.txt")
    release = read(API + "%s/releases/tags/%s" % (UPSTREAM, tag))
    commit = read(API + "%s/commits/%s" % (UPSTREAM, tag))["sha"]
    archives = {"metal": archive(release, "llama-%s-bin-macos-arm64.tar.gz" % tag, folder, fetch)}
    source = measured(SITE + "%s/archive/%s.tar.gz" % (UPSTREAM, commit), folder, fetch)
    prefix = "managed-llama-cpp-%s-glibc228-" % tag
    ours = sorted((one for one in read(API + OURS + "/releases?per_page=100") if one["tag_name"].startswith(prefix)), key=lambda one: one["tag_name"])
    for kind in LINUX if ours else ():
        archives[kind] = archive(ours[-1], "llama-%s-bin-glibc228-%s-x64.tar.gz" % (tag, kind), folder, fetch)
    return {"published_at": release["published_at"], "source": {"commit": commit, "sha256": source["sha256"]}, "archives": archives}


def moved(table: Dict[str, Any], tag: str, found: Dict[str, Any]) -> Dict[str, Any]:
    """The table with this build as the current one. An archive that the table already pins never changes: results were made with it."""
    before = table["builds"].get(tag)
    if before and (before["source"] != found["source"] or any(found["archives"].get(kind, pin) != pin for kind, pin in before["archives"].items())):
        raise PinError("%s is in the table with other digests. A pinned build never changes; find out why it did" % tag)
    if before:
        found = {**found, "archives": {**found["archives"], **before["archives"]}}
    return {**table, "current": tag, "builds": {tag: found, **{name: one for name, one in table["builds"].items() if name != tag}}}


def checks(tag: str, before: str, found: Dict[str, Any], today: datetime.datetime) -> List[str]:
    age = (today - datetime.datetime.fromisoformat(found["published_at"].replace("Z", "+00:00"))).days
    lines = ["%s is %d day%s old%s." % (tag, age, "" if age == 1 else "s", "" if age >= OLD_ENOUGH_DAYS else ": younger than the %d days that give upstream time to notice a fault" % OLD_ENOUGH_DAYS),
             "", "Before this goes anywhere:",
             "  Read what changed: %s%s/compare/%s...%s" % (SITE, UPSTREAM, before, tag),
             "  Look for faults that name it: %s%s/issues?q=is%%3Aissue+created%%3A%%3E%s" % (SITE, UPSTREAM, found["published_at"][:10])]
    if not all(kind in found["archives"] for kind in LINUX):
        lines += ["  Linux has no archive yet, and a run there says so. Push the branch, then build them (about two hours) and publish both as a pre-release:",
                  "    gh workflow run portable-linux-runtime.yml --repo %s --ref <branch> -f index_build=%s" % (OURS, tag),
                  "    gh release create managed-llama-cpp-%s-glibc228-<yyyymmdd> --repo %s --prerelease llama-%s-bin-glibc228-*-x64.tar.gz" % (tag, OURS, tag),
                  "    python3 scripts/propose_llama_cpp_pin.py %s" % tag]
    lines += ["  The build's sampler defaults need a record, its digest in llama_cpp_sampler_defaults.py, and a check on each kind of machine: scripts/check_llama_cpp_sampler_defaults.py."]
    return lines + ["  Then the checks on real machines, old build against new: docs/contributing/runtime-updates.md, \"Move the capability index's build\"."]


def main(argv: Optional[List[str]] = None, table: Path = TABLE) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag", help="the upstream release, such as b13714")
    args = parser.parse_args(argv)
    try:
        held = json.loads(table.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            after = moved(held, args.tag, entry(args.tag, Path(folder)))
    except (PinError, OSError, KeyError, ValueError, tarfile.TarError) as error:
        print("Nothing was changed: %s" % error, file=sys.stderr)
        return 1
    table.write_text(json.dumps(after, indent=2) + "\n", encoding="utf-8")
    earlier = next((name for name in after["builds"] if name != args.tag), args.tag)
    print("\n".join(["%s -> %s in %s" % (held["current"], args.tag, table.name),
                     *checks(args.tag, earlier, after["builds"][args.tag], datetime.datetime.now(datetime.timezone.utc))]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
