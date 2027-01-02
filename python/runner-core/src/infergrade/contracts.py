"""Runner-owned contract publication helpers."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from infergrade import __version__
from infergrade.paths import runner_root


def repo_root() -> Path:
    """Return the repository root for the Runner workspace."""
    return runner_root()


def contract_manifest_path(root: Optional[Path] = None) -> Path:
    """Return the path to the Runner-owned contract manifest."""
    base = Path(root) if root is not None else repo_root()
    return base / "schemas" / "contract_manifest.json"


def load_contract_manifest(root: Optional[Path] = None) -> Dict[str, Any]:
    """Load the contract manifest and normalize its declared version."""
    path = contract_manifest_path(root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["contract_version"] = str(manifest.get("contract_version") or __version__)
    manifest["publisher"] = str(manifest.get("publisher") or "infergrade-runner")
    return manifest


# The settings rule in a bundle: its test vectors, and one copy of the module that implements it, each with its SHA-256 in the manifest.
# The copy is data like the vectors. A digest says which bytes were reviewed, and gives nobody leave to run them: whoever uses the copy pins
# the rule's version, the Runner revision, the module's digest and each vector file's digest for itself, apart from this manifest. Runner
# never runs the bundle's copy. It runs its own module.
SETTINGS_RULE_SOURCE = "python/runner-core/src/infergrade/settings_rule.py"  # where the module is in this repository
SETTINGS_RULE_MODULE = "schemas/settings_rule/%s/settings_rule.py"  # where its copy is in a bundle, by the rule's version: the one fixed place


def settings_rule_files(manifest: Dict[str, Any]) -> List[str]:
    """The files of the settings rule that a manifest declares: the schema of its test vectors, then the vector files. None where it declares no rule."""
    declared = manifest.get("settings_rule") or {}
    return [declared["vector_schema"], *declared["vector_files"]] if declared else []


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings_rule_problem(manifest: Dict[str, Any], base: Path, bundle_dir: Optional[Path] = None) -> Optional[str]:
    """Why the settings rule that a manifest declares is not what lies in the repository, or in a bundle that was written from it. None where all is as declared.

    The module's copy has one fixed place and comes from one fixed file. Every file is there, each vector file is of the declared
    version of the rule, and each file has the SHA-256 that the manifest gives it: the module, the schema of the vectors and every vector file.
    """
    declared = manifest.get("settings_rule")
    if not declared:
        return None
    try:
        module = SETTINGS_RULE_MODULE % declared["version"]
        files = settings_rule_files(manifest)
        if declared["module"] != module or declared["module_source"] != SETTINGS_RULE_SOURCE:
            return "the settings rule's module is copied from %s to %s, and the contract manifest says otherwise" % (SETTINGS_RULE_SOURCE, module)
        if set(declared["sha256"]) != {module, *files} or len(set(files)) != len(files):
            return "the contract manifest must give one SHA-256 for the settings rule's module, for the schema of its vectors and for each vector file, and for nothing else"
        for relative_path in [module, *files]:
            path = (bundle_dir / relative_path) if bundle_dir is not None else base / (SETTINGS_RULE_SOURCE if relative_path == module else relative_path)
            if not path.is_file():
                return "%s is not there" % (relative_path if bundle_dir is not None else path.relative_to(base))
            if _sha256(path) != declared["sha256"][relative_path]:
                return "%s is not the file whose SHA-256 the contract manifest gives for %s" % (path.relative_to(bundle_dir if bundle_dir is not None else base), relative_path)
        for relative_path in files[1:]:
            held = json.loads(((bundle_dir or base) / relative_path).read_text(encoding="utf-8")).get("settings_rule")
            if held != declared["version"]:
                return "%s holds vectors of settings rule %s, and the contract manifest names %s" % (relative_path, held, declared["version"])
    except (KeyError, TypeError, ValueError, OSError) as error:
        return "the contract manifest's settings_rule cannot be read: %s" % type(error).__name__
    return None


def export_contract_bundle(output_dir: Optional[Path] = None, root: Optional[Path] = None) -> Path:
    """Export the Runner contract bundle into a versioned directory."""
    base = Path(root) if root is not None else repo_root()
    manifest = load_contract_manifest(base)
    contract_version = manifest["contract_version"]
    problem = settings_rule_problem(manifest, base)  # before anything is written: a rule that is not what the manifest declares makes no bundle
    if problem:
        raise ValueError(problem)
    destination_root = Path(output_dir) if output_dir is not None else (base / "dist" / "contracts")
    bundle_dir = destination_root / contract_version
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    for relative_path in manifest.get("schema_files", []):
        _copy_relative_path(base, bundle_dir, relative_path)
    for relative_path in manifest.get("example_files", []):
        _copy_relative_path(base, bundle_dir, relative_path)
    for relative_path in manifest.get("catalog_files", []):
        _copy_relative_path(base, bundle_dir, relative_path)
    for relative_path in manifest.get("policy_files", []):
        _copy_relative_path(base, bundle_dir, relative_path)
    for relative_path in manifest.get("supporting_docs", []):
        _copy_relative_path(base, bundle_dir, relative_path)
    for relative_path in settings_rule_files(manifest):
        _copy_relative_path(base, bundle_dir, relative_path)
    if manifest.get("settings_rule"):
        copy = bundle_dir / manifest["settings_rule"]["module"]
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / SETTINGS_RULE_SOURCE, copy)  # the bytes and nothing of the file's mode: the copy is not a program of the bundle
        problem = settings_rule_problem(manifest, base, bundle_dir)  # and what was written is read again
        if problem:
            shutil.rmtree(bundle_dir)
            raise ValueError(problem)

    export_manifest = dict(manifest)
    export_manifest["bundle_root"] = "."
    export_manifest["exported_by"] = "infergrade-runner"
    export_manifest["export_format"] = "contract_bundle_v1"
    (bundle_dir / "contract_manifest.json").write_text(
        json.dumps(export_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return bundle_dir


def _copy_relative_path(base: Path, bundle_dir: Path, relative_path: str) -> None:
    """Copy one repo-relative file into the exported bundle."""
    source = base / relative_path
    if not source.exists():
        raise FileNotFoundError("Contract export source does not exist: %s" % relative_path)
    destination = bundle_dir / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
