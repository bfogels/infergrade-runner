#!/usr/bin/env python3
"""Download the current upstream runtime archives and check them against their pins.

Confirms each SHA-256 and size (including CUDA companion archives), the
expected binaries, and that the Linux entries
declare the glibc/libstdc++ their binaries really need. Upstream can change its
build host in any release; a stale minimum lets Runner install a build that
cannot start. Nothing in an archive is executed.
"""

import argparse
import concurrent.futures
import contextlib
import json
import pathlib
import re
import sys
import tarfile
import zipfile
from typing import Any, Dict, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import pinned_download  # noqa: E402

MANIFEST = ROOT / "runtime" / "llama_cpp_native_releases.json"


def highest_symbols(data: bytes) -> Tuple[Tuple[int, int], int]:
    """Highest GLIBC_2.N and GLIBCXX_3.4.N version named in an ELF file."""
    glibc = [(2, int(item)) for item in re.findall(rb"GLIBC_2\.([0-9]+)", data)]
    glibcxx = [int(item) for item in re.findall(rb"GLIBCXX_3\.4\.([0-9]+)", data)]
    return max(glibc, default=(0, 0)), max(glibcxx, default=0)


def matches_pin(pin: Dict[str, Any], path: pathlib.Path) -> bool:
    return path.is_file() and path.stat().st_size == pin["size_bytes"] and pinned_download.sha256_of(path) == pin["sha256"]


def check(row: Dict[str, Any], path: pathlib.Path) -> List[str]:
    archive = row["archive"]
    if not matches_pin(archive, path):
        return ["archive does not match its pinned SHA-256 and size"]
    problems: List[str] = []
    glibc, glibcxx = (0, 0), 0
    if archive["format"] == "zip":
        with zipfile.ZipFile(path) as bundle:
            names = {name.rsplit("/", 1)[-1] for name in bundle.namelist()}
    else:
        names = set()
        with tarfile.open(path) as bundle:
            for member in bundle:
                names.add(member.name.rsplit("/", 1)[-1])
                if row["platform"]["system"] != "linux" or not member.isfile():
                    continue
                data = bundle.extractfile(member).read()
                if data.startswith(b"\x7fELF"):
                    found_c, found_cxx = highest_symbols(data)
                    glibc, glibcxx = max(glibc, found_c), max(glibcxx, found_cxx)
    missing = sorted(set(row["expected_binaries"]) - names)
    if missing:
        problems.append("missing binaries: " + ", ".join(missing))
    if row["platform"]["system"] == "linux":
        needed = {"minimum_glibc": "%d.%d" % glibc, "minimum_glibcxx": "3.4.%d" % glibcxx}
        for key, value in needed.items():
            if row["platform"].get(key) != value:
                problems.append(f"{key} is {row['platform'].get(key)}, but the binaries need {value}")
    return problems


def fetch(pin: Dict[str, Any], cache: pathlib.Path) -> pathlib.Path:
    path = cache / pin["sha256"]
    if not path.exists():
        with contextlib.suppress(pinned_download.NotThePinnedFile):  # the check of the archive reports it, beside the others
            pinned_download.download(pin["url"], path, pin["sha256"], pin["size_bytes"])
    return path


def verify(row: Dict[str, Any], cache: pathlib.Path) -> List[str]:
    problems = check(row, fetch(row["archive"], cache))
    for companion in row["dependencies"]:
        if not matches_pin(companion, fetch(companion, cache)):
            problems.append(f"{companion['url'].rsplit('/', 1)[1]} does not match its pinned SHA-256 and size")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", type=pathlib.Path, required=True, help="where downloads are kept")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args(argv)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    # InferGrade's own portable builds enforce their limits when they are built.
    rows = [row for row in manifest["runtimes"]
            if row["channel"] != "previous_release" and "build_origin" not in row]
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for row, problems in zip(rows, pool.map(lambda item: verify(item, args.cache_dir), rows)):
            failed = failed or bool(problems)
            print(f"{'FAIL' if problems else 'ok  '} {row['runtime_id']}" + "".join(f"\n     {item}" for item in problems))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
