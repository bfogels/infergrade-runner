#!/usr/bin/env python3
"""Install one signed-catalog runtime into an empty cache, then roll it back.

Uses the real Runner CLI and the public catalog. With --catalog-dir it installs
from a local generation instead, whose own root is then trusted; that rehearses
the steps and says nothing about what production serves.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess

SECRETS = {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "INFERGRADE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"}
SYSTEMS = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}
ARCHES = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "AMD64": "x86_64"}


def pick_target(targets, system, arch):
    """First usable llama.cpp target for this machine, in name order."""
    for name in sorted(targets):
        custom = targets[name].get("custom", {})
        if (custom.get("system"), custom.get("arch")) != (system, arch):
            continue
        if custom.get("revoked") is True or custom.get("maturity") == "revoked":
            continue
        if custom.get("runtime_family") == "llama.cpp":
            return name, custom
    raise ValueError("the catalog has no usable llama.cpp target for %s/%s" % (system, arch))


def selected_build(cache):
    record = json.loads((cache / "llama.cpp" / "selected_runtime.json").read_text(encoding="utf-8"))
    return record.get("selection", record)["runtime_build"]["runtime_build_id"]


def smoke(cli, output, catalog_dir=None, host=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cache = output / "cache"
    env = {key: value for key, value in os.environ.items() if key not in SECRETS}
    env["INFERGRADE_RUNTIME_CACHE_DIR"] = str(cache)

    def run(name, *args):
        done = subprocess.run([str(cli), "runtime", *args], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=600)
        if done.returncode:
            reason = (done.stderr.strip().splitlines() or ["no message"])[0]
            raise ValueError("%s failed: %s" % (name, reason))
        (output / (name + ".json")).write_text(done.stdout, encoding="utf-8")
        return json.loads(done.stdout)

    local = []
    if catalog_dir:
        local = ["--catalog-dir", str(catalog_dir), "--pinned-root", str(catalog_dir / "root.json"),
                 "--cache-dir", str(cache / "rehearsal-catalog")]
        activation = run("catalog", "catalog-verify", *local)
    else:
        activation = run("catalog", "catalog-refresh")
    system, arch = host or (SYSTEMS[os.uname().sysname], ARCHES[os.uname().machine])
    name, custom = pick_target(activation["catalog"]["targets"], system, arch)
    wanted, fallback = custom["runtime_build_id"], custom["rollback_runtime_build_id"]

    def expect(step, build):
        seen = selected_build(cache)
        if seen != build:
            raise ValueError("%s selected build %s, expected %s" % (step, seen, build))

    run("rollback-build", "install", "--runtime-id", custom["rollback_runtime_id"])
    expect("installing the rollback build", fallback)
    consent = ["--target", name, "--consent-build", wanted]
    if catalog_dir:
        run("install", "catalog-install", *local, *consent)
    else:
        run("install", "catalog-use", *consent)
    expect("the catalog install", wanted)
    run("rollback", "rollback", "--runtime-build-id", fallback)
    expect("the rollback", fallback)
    report = {"status": "passed", "source": "local_rehearsal" if catalog_dir else "public_catalog",
              "target": name, "installed_build_id": wanted, "rolled_back_to": fallback,
              "catalog_versions": activation["catalog"]["versions"]}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new directory; holds the empty cache")
    parser.add_argument("--catalog-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(smoke(args.cli.resolve(), args.output, args.catalog_dir), indent=2, sort_keys=True))
    except ValueError as error:
        raise SystemExit("Catalog install check failed: %s" % error)


if __name__ == "__main__":
    main()
