#!/usr/bin/env python3
"""Build the offline IFBench and IFStruct scorer bundle from pinned, hash-checked sources.

Packaging only; a benchmark run never downloads anything. The bundle holds no
compiled code and no interpreter (it runs under the native IFEval bundle's), so
it is identical on every platform and needs no signing or resealing. Assets are
fetched by exact URL and digest. Nothing is installed by package name: neither
project is registered on PyPI, so anyone could claim the names.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile

from prepare_native_ifeval_bundle import digest, extract_wheel, fetch, safe_relative

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "runtime/public_evaluators.json"
BOOTSTRAP = ROOT / "runtime/public_evaluators_bootstrap.py"
RECEIPT = "infergrade-public-evaluators-receipt.json"
CACHE = "~/.cache/infergrade/native-ifeval-build"
NLTK_FOLDER_NOTE = (b"Empty on purpose. IFBench's instructions.py creates this folder when it is imported.\n"
                    b"The language data it uses is in nltk_data at the top of this bundle.\n")


def _write(target, data):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)


def extract_members(archive, members, destination):
    """Copy only the reviewed files out of an archive, each checked against its own digest."""
    remaining = dict(members)
    if archive_is_zip(archive):
        with zipfile.ZipFile(archive) as source:
            for name, item in members.items():
                if source.getinfo(name).file_size > 16 * 1024 * 1024:
                    raise ValueError("evaluator archive member is too large")
                _take(source.read(name), name, item, destination, remaining)
    else:
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                if member.name in members:
                    if not member.isfile() or member.size > 16 * 1024 * 1024:
                        raise ValueError("evaluator archive member is not a regular reviewed file")
                    _take(source.extractfile(member).read(), member.name, members[member.name], destination, remaining)
    if remaining:
        raise ValueError("evaluator archive is missing a reviewed file")


def archive_is_zip(path):
    return zipfile.is_zipfile(path)


def _take(data, name, item, destination, remaining):
    if hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("evaluator archive member differs from its reviewed digest: " + name)
    _write(destination.joinpath(*safe_relative(item["path"]).parts), data)
    del remaining[name]


def prepare(output, cache):
    output, cache = Path(output).resolve(), Path(cache).expanduser()
    if output.exists():
        raise ValueError("output already exists; choose a new staging directory")
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="public-evaluators-", dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        (bundle / "dependencies").mkdir(parents=True)
        for name, expected in manifest["source_files"].items():
            relative = safe_relative(name)
            source = ROOT.joinpath(*relative.parts)
            if relative.parts[0] != "third_party" or digest(source) != expected:
                raise ValueError("vendored scorer differs from the reviewed manifest: " + name)
            _write(bundle / "source" / Path(*relative.parts[1:]), source.read_bytes())
        for package in manifest["packages"].values():
            archive = fetch(package, cache)
            if "members" in package:
                extract_members(archive, package["members"], bundle)
            else:
                extract_wheel(archive, bundle / "dependencies")
        for asset in manifest["language_data"]:
            extract_members(fetch(asset, cache), asset["members"], bundle)
        for asset in manifest["datasets"].values():
            _write(bundle.joinpath(*safe_relative(asset["path"]).parts), fetch(asset, cache).read_bytes())
        # The official IFBench module creates this folder beside itself when imported. Shipping it, with one
        # listed file, keeps the installed bundle unchanged and lets it run from a read-only location.
        _write(bundle / "source/ifbench/ifbench/.nltk_data/README", NLTK_FOLDER_NOTE)
        _write(bundle / "bootstrap.py", BOOTSTRAP.read_bytes())
        _write(bundle / "manifest.json", raw)
        files = {}
        for path in sorted(bundle.rglob("*"), key=lambda item: item.relative_to(bundle).as_posix()):
            if path.is_symlink():
                raise ValueError("public evaluator bundle contains a link")
            if path.is_file():
                if path.suffix.lower() in (".so", ".pyd", ".dll", ".dylib", ".exe"):
                    raise ValueError("public evaluator bundle must not contain compiled code")
                files[path.relative_to(bundle).as_posix()] = digest(path)
        receipt = {"schema_version": "infergrade.public_evaluators_receipt.v1",
                   "manifest_sha256": hashlib.sha256(raw).hexdigest(), "files": files}
        # Bytes, not text: the receipt digest is pinned in Runner and must match on Windows too.
        _write(bundle / RECEIPT, (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        os.replace(bundle, output)
    return output


def prepare_package(output, cache=CACHE):
    """Rebuild in place for a package, and refuse a bundle Runner would not accept."""
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="public-evaluators-stage-", dir=output.parent) as temporary:
        staged = prepare(Path(temporary) / "prepared", cache)
        if digest(staged / RECEIPT) != pinned_receipt():
            raise ValueError("built scorer bundle differs from the receipt pinned in Runner")
        if output.exists():
            shutil.rmtree(output)
        os.replace(staged, output)
    return output


def pinned_receipt():
    for line in (ROOT / "python/runner-core/src/infergrade/public_evaluators.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("RECEIPT_SHA256 = "):
            return line.split('"')[1]
    raise ValueError("Runner does not pin a public evaluator receipt")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--cache-dir", default=CACHE)
    parser.add_argument("--replace", action="store_true", help="rebuild in place and require the receipt pinned in Runner")
    args = parser.parse_args()
    output = (prepare_package if args.replace else prepare)(args.output, args.cache_dir)
    print("public_evaluators_receipt_sha256=" + digest(output / RECEIPT))


if __name__ == "__main__":
    main()
