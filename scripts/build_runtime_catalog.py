#!/usr/bin/env python3
"""Create and sign InferGrade runtime catalog metadata.

The root ceremony is deliberately detached from routine catalog publication:
each root custodian signs an identical public-only payload independently, while
targets, snapshot, and timestamp metadata use separate online-role keys.
"""

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


SPEC_VERSION = "infergrade_runtime_catalog_v1"
ROOT_KEY_NAMES = ("root-1", "root-2", "root-3")
KEY_NAMES = ROOT_KEY_NAMES + ("timestamp", "snapshot", "targets")
ONLINE_KEY_NAMES = ("timestamp", "snapshot", "targets")
ED25519_DER_PREFIX = bytes.fromhex("302a300506032b6570032100")
LOWER_HEX = frozenset("0123456789abcdef")
OPENSSL_MINIMUM_VERSION = (3, 0)


# Homebrew keeps OpenSSL 3 here and does not always link it onto PATH.
OPENSSL_USUAL_PLACES = (
    "/opt/homebrew/opt/openssl@3/bin/openssl",
    "/usr/local/opt/openssl@3/bin/openssl",
)


@functools.lru_cache(maxsize=4)
def _validated_openssl_binary(configured, path_value):
    """Return the first OpenSSL 3: OPENSSL_BIN alone if set, else each one on PATH, else Homebrew's."""
    if configured:
        candidates = [configured]
    else:
        folders = [folder for folder in path_value.split(os.pathsep) if folder]
        candidates = [os.path.join(folder, "openssl") for folder in folders]
        candidates += OPENSSL_USUAL_PLACES
    refused = []
    for candidate in dict.fromkeys(candidates):
        resolved = shutil.which(candidate, path=path_value)
        if not resolved:
            continue
        result = subprocess.run(
            [resolved, "version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        output = (result.stdout or result.stderr or b"").decode("utf-8", errors="replace").strip()
        match = re.match(r"^OpenSSL\s+(\d+)\.(\d+)(?:\.\d+)?", output)
        if result.returncode == 0 and match and tuple(map(int, match.groups())) >= OPENSSL_MINIMUM_VERSION:
            return resolved
        refused.append("%s reports %r" % (resolved, output or "no version"))
    raise SystemExit(
        "OpenSSL 3.0 or newer is required for Ed25519 runtime catalog signing; %s. "
        "Install it (macOS: brew install openssl@3, Debian or Ubuntu: apt install openssl) "
        "or set OPENSSL_BIN to an OpenSSL 3 executable."
        % ("; ".join(refused) or "%r was not found" % (configured or "openssl"))
    )


def openssl_binary():
    return _validated_openssl_binary(
        os.environ.get("OPENSSL_BIN", "").strip(),
        os.environ.get("PATH", ""),
    )


def run_openssl(arguments, *, operation, stdout=subprocess.DEVNULL):
    try:
        return subprocess.run(
            [openssl_binary(), *arguments],
            check=True,
            stdout=stdout,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or b"").decode("utf-8", errors="replace").strip()
        raise SystemExit(
            "OpenSSL failed while %s: %s"
            % (operation, detail or "exit status %s" % error.returncode)
        ) from error


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def require_external_path(repo_root, path):
    repo_root = repo_root.resolve()
    path = path.expanduser().resolve()
    if path == repo_root or repo_root in path.parents:
        raise SystemExit("Refusing to store runtime catalog private keys inside the repository.")
    return path


def create_key(key_name, private_key, public_key):
    if key_name not in KEY_NAMES:
        raise SystemExit("Unknown runtime catalog key: %s" % key_name)
    for path in (private_key, public_key):
        if path.exists():
            raise SystemExit("Refusing to overwrite existing key material: %s" % path)
        path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(private_key.parent, 0o700)
    run_openssl(
        ["genpkey", "-algorithm", "ED25519", "-out", str(private_key)],
        operation="generating %s" % key_name,
    )
    os.chmod(private_key, 0o600)
    public_key.write_bytes(
        encoded(
            {
                "keyid": key_name,
                "keytype": "ed25519",
                "public_key_hex": public_key_hex(private_key),
            }
        )
    )
    os.chmod(public_key, 0o644)


def public_key_hex(path):
    result = run_openssl(
        ["pkey", "-in", str(path), "-pubout", "-outform", "DER"],
        operation="reading the Ed25519 public key from %s" % path,
        stdout=subprocess.PIPE,
    )
    if not result.stdout.startswith(ED25519_DER_PREFIX) or len(result.stdout) != 44:
        raise SystemExit("OpenSSL returned an invalid Ed25519 public key for %s" % path)
    return result.stdout[-32:].hex()


def sign_bytes(path, payload):
    with tempfile.NamedTemporaryFile() as source, tempfile.NamedTemporaryFile() as signature:
        source.write(payload)
        source.flush()
        run_openssl(
            [
                "pkeyutl", "-sign", "-rawin", "-inkey", str(path),
                "-in", source.name, "-out", signature.name,
            ],
            operation="signing runtime catalog metadata with %s" % path,
        )
        signature.seek(0)
        return signature.read().hex()


def verify_signature(public_key, payload, signature_hex):
    try:
        raw_public = bytes.fromhex(public_key)
        signature = bytes.fromhex(signature_hex)
    except ValueError:
        return False
    if len(raw_public) != 32 or len(signature) != 64:
        return False
    with tempfile.NamedTemporaryFile() as key_file:
        with tempfile.NamedTemporaryFile() as source:
            with tempfile.NamedTemporaryFile() as signature_file:
                key_file.write(ED25519_DER_PREFIX + raw_public)
                key_file.flush()
                source.write(payload)
                source.flush()
                signature_file.write(signature)
                signature_file.flush()
                result = subprocess.run(
                    [
                        openssl_binary(), "pkeyutl", "-verify", "-rawin", "-pubin",
                        "-keyform", "DER", "-inkey", key_file.name, "-in",
                        source.name, "-sigfile", signature_file.name,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
    return result.returncode == 0


def load_public_key(path, expected_name=None):
    value = json.loads(path.read_text(encoding="utf-8"))
    name = value.get("keyid")
    if expected_name and name != expected_name:
        raise SystemExit(
            "Public key %s identifies %r, expected %r" % (path, name, expected_name)
        )
    if name not in KEY_NAMES or value.get("keytype") != "ed25519":
        raise SystemExit("Invalid runtime catalog public-key descriptor: %s" % path)
    key_hex = value.get("public_key_hex", "")
    if len(key_hex) != 64 or any(character not in LOWER_HEX for character in key_hex):
        raise SystemExit("Invalid Ed25519 public key in %s" % path)
    return name, {"keytype": "ed25519", "public_key_hex": key_hex}


def prepare_root(source_path, public_key_paths, output):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    keys = {}
    for path in public_key_paths:
        name, value = load_public_key(path)
        if name in keys:
            raise SystemExit("Duplicate public key descriptor: %s" % name)
        keys[name] = value
    missing = sorted(set(KEY_NAMES) - set(keys))
    if missing:
        raise SystemExit("Missing public key descriptors: %s" % ", ".join(missing))
    public_values = [value["public_key_hex"] for value in keys.values()]
    if len(set(public_values)) != len(public_values):
        raise SystemExit("Runtime catalog roles must use distinct public keys.")
    signed = {
        "_type": "root",
        "spec_version": SPEC_VERSION,
        "version": source["versions"]["root"],
        "expires_unix": source["expires_unix"]["root"],
        "keys": keys,
        "roles": {
            "root": {"keyids": list(ROOT_KEY_NAMES), "threshold": 2},
            "timestamp": {"keyids": ["timestamp"], "threshold": 1},
            "snapshot": {"keyids": ["snapshot"], "threshold": 1},
            "targets": {"keyids": ["targets"], "threshold": 1},
        },
        "publisher_policies": source["publisher_policies"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(signed))


def sign_root(payload_path, key_name, private_key, output):
    if key_name not in ROOT_KEY_NAMES:
        raise SystemExit("Only a configured root key may sign a root payload.")
    signed = json.loads(payload_path.read_text(encoding="utf-8"))
    expected = signed["keys"][key_name]["public_key_hex"]
    if public_key_hex(private_key) != expected:
        raise SystemExit("Private key does not match %s in the root payload." % key_name)
    payload = canonical_bytes(signed)
    value = {
        "keyid": key_name,
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "sig_hex": sign_bytes(private_key, payload),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(value))


def verify_root(root):
    signed = root.get("signed", {})
    if signed.get("_type") != "root" or signed.get("spec_version") != SPEC_VERSION:
        raise SystemExit("Invalid runtime catalog root payload.")
    keys = signed.get("keys", {})
    if set(keys) != set(KEY_NAMES):
        raise SystemExit("Runtime catalog root must contain the exact configured key set.")
    public_values = []
    for keyid in KEY_NAMES:
        key = keys.get(keyid, {})
        key_hex = key.get("public_key_hex", "")
        if (
            key.get("keytype") != "ed25519"
            or len(key_hex) != 64
            or any(character not in LOWER_HEX for character in key_hex)
        ):
            raise SystemExit("Runtime catalog root contains an invalid key: %s" % keyid)
        public_values.append(key_hex)
    if len(set(public_values)) != len(public_values):
        raise SystemExit("Runtime catalog root roles must use distinct public keys.")
    roles = signed.get("roles", {})
    expected_roles = {
        "root": {"keyids": list(ROOT_KEY_NAMES), "threshold": 2},
        "timestamp": {"keyids": ["timestamp"], "threshold": 1},
        "snapshot": {"keyids": ["snapshot"], "threshold": 1},
        "targets": {"keyids": ["targets"], "threshold": 1},
    }
    if roles != expected_roles:
        raise SystemExit("Runtime catalog root must use the exact configured role policy.")
    keyids = roles["root"]["keyids"]
    threshold = roles["root"]["threshold"]
    payload = canonical_bytes(signed)
    valid = set()
    for signature in root.get("signatures", []):
        keyid = signature.get("keyid")
        key = keys.get(keyid, {})
        if keyid in keyids and verify_signature(
            key.get("public_key_hex", ""), payload, signature.get("sig_hex", "")
        ):
            valid.add(keyid)
    if len(valid) < threshold:
        raise SystemExit("Runtime catalog root signature threshold was not met.")


def assemble_root(payload_path, signature_paths, output):
    signed = json.loads(payload_path.read_text(encoding="utf-8"))
    payload = canonical_bytes(signed)
    payload_digest = hashlib.sha256(payload).hexdigest()
    signatures = []
    seen = set()
    for path in signature_paths:
        signature = json.loads(path.read_text(encoding="utf-8"))
        keyid = signature.get("keyid")
        if keyid in seen:
            raise SystemExit("Duplicate detached root signature: %s" % keyid)
        if signature.get("payload_sha256") != payload_digest:
            raise SystemExit("Detached signature does not match the root payload: %s" % path)
        seen.add(keyid)
        signatures.append({"keyid": keyid, "sig_hex": signature.get("sig_hex")})
    root = {
        "signed": signed,
        "signatures": sorted(signatures, key=lambda item: item["keyid"]),
    }
    verify_root(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(root))


def envelope(signed, signer, private_key):
    return {
        "signed": signed,
        "signatures": [
            {
                "keyid": signer,
                "sig_hex": sign_bytes(private_key, canonical_bytes(signed)),
            }
        ],
    }


def verify_role(root, role_name, value):
    signed = value.get("signed", {})
    if (
        signed.get("_type") != role_name
        or signed.get("spec_version") != SPEC_VERSION
        or not isinstance(signed.get("version"), int)
        or signed["version"] < 1
        or not isinstance(signed.get("expires_unix"), int)
        or signed["expires_unix"] < 1
    ):
        raise SystemExit("Invalid runtime catalog %s payload." % role_name)
    role = root["signed"]["roles"][role_name]
    allowed = set(role["keyids"])
    payload = canonical_bytes(signed)
    valid = set()
    seen = set()
    for signature in value.get("signatures", []):
        keyid = signature.get("keyid")
        if keyid in seen:
            raise SystemExit("Duplicate runtime catalog %s signature." % role_name)
        seen.add(keyid)
        if keyid not in allowed:
            raise SystemExit("Unexpected signer for runtime catalog %s." % role_name)
        key = root["signed"]["keys"][keyid]
        if verify_signature(key["public_key_hex"], payload, signature.get("sig_hex", "")):
            valid.add(keyid)
    if len(valid) < role["threshold"]:
        raise SystemExit("Runtime catalog %s signature threshold was not met." % role_name)
    return signed


def meta_reference(version, payload):
    return {
        "version": version,
        "length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def require_matching_online_key(root, role_name, private_key):
    if public_key_hex(private_key) != root["signed"]["keys"][role_name]["public_key_hex"]:
        raise SystemExit("Online private key does not match root role: %s" % role_name)


def staged_targets_signed(source):
    return {
        "_type": "targets", "spec_version": SPEC_VERSION,
        "version": source["versions"]["targets"],
        "expires_unix": source["expires_unix"]["targets"],
        "signing_environment": source.get("signing_environment", "review_candidate"),
        "targets": source["targets"],
    }


def staged_snapshot_signed(source, targets_bytes):
    return {
        "_type": "snapshot", "spec_version": SPEC_VERSION,
        "version": source["versions"]["snapshot"],
        "expires_unix": source["expires_unix"]["snapshot"],
        "meta": {"targets.json": meta_reference(source["versions"]["targets"], targets_bytes)},
    }


def build_targets_snapshot(
    source_path, root_path, targets_private_key, snapshot_private_key, output_dir
):
    source = json.loads(source_path.read_text(encoding="utf-8"))
    root = json.loads(root_path.read_text(encoding="utf-8"))
    verify_root(root)
    root_signed = root["signed"]
    if source["versions"]["root"] != root_signed["version"]:
        raise SystemExit("Source root version does not match the assembled root.")
    require_matching_online_key(root, "targets", targets_private_key)
    require_matching_online_key(root, "snapshot", snapshot_private_key)
    targets = envelope(staged_targets_signed(source), "targets", targets_private_key)
    targets_bytes = encoded(targets)
    snapshot = envelope(
        staged_snapshot_signed(source, targets_bytes), "snapshot", snapshot_private_key
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "root.json").write_bytes(encoded(root))
    (output_dir / "targets.json").write_bytes(targets_bytes)
    (output_dir / "snapshot.json").write_bytes(encoded(snapshot))


TIMESTAMP_MIN_LIFETIME_SECONDS = 7 * 24 * 60 * 60
TIMESTAMP_MAX_LIFETIME_SECONDS = 31 * 24 * 60 * 60
U64_MAX = 2 ** 64 - 1  # Runner reads versions, expiries and lengths with as_u64.


def require_metadata_int(value, label):
    if type(value) is not int or not 1 <= value <= U64_MAX:
        raise SystemExit("Runtime catalog %s must be an integer in the u64 range." % label)
    return value


def verify_meta_reference(container, name, version, payload):
    """Compare encoded values so floats and booleans cannot stand in for integers."""
    actual = container.get("meta", {}).get(name)
    if not isinstance(actual, dict) or (
        canonical_bytes(actual) != canonical_bytes(meta_reference(version, payload))
    ):
        raise SystemExit("Runtime catalog %s reference does not match signed bytes." % name)


def sibling_targets_path(snapshot_path, targets_path):
    return targets_path if targets_path is not None else snapshot_path.parent / "targets.json"


def load_signing_inputs(root_path, snapshot_path, targets_path):
    snapshot_bytes = snapshot_path.read_bytes()
    targets_bytes = sibling_targets_path(snapshot_path, targets_path).read_bytes()
    return (
        json.loads(root_path.read_text(encoding="utf-8")),
        json.loads(snapshot_bytes), snapshot_bytes,
        json.loads(targets_bytes), targets_bytes,
    )


def verify_timestamp_signing_inputs(
    root, snapshot, targets, targets_bytes, expires_unix, now
):
    """Shared pre-sign validation for every timestamp signature.

    Performs no private-key operation. Callers must run it, and their own
    version checks, before require_matching_online_key or envelope.
    """
    verify_root(root)
    roles = {
        "root": root["signed"],
        "snapshot": verify_role(root, "snapshot", snapshot),
        "targets": verify_role(root, "targets", targets),
    }
    for role_name, signed in roles.items():
        require_metadata_int(signed.get("version"), role_name + " version")
        require_metadata_int(signed.get("expires_unix"), role_name + " expiry")
    require_metadata_int(expires_unix, "proposed timestamp expiry")
    verify_meta_reference(
        roles["snapshot"], "targets.json", roles["targets"]["version"], targets_bytes
    )
    for role_name, signed in roles.items():
        if signed["expires_unix"] <= now:
            raise SystemExit(
                "Refusing to sign timestamp: runtime catalog %s metadata is expired." % role_name
            )
    if not (
        now + TIMESTAMP_MIN_LIFETIME_SECONDS < expires_unix
        <= now + TIMESTAMP_MAX_LIFETIME_SECONDS
    ):
        raise SystemExit(
            "Timestamp expiry must be more than 7 days and at most 31 days from now."
        )
    for role_name, signed in roles.items():
        if expires_unix > signed["expires_unix"]:
            raise SystemExit(
                "Refusing to sign timestamp: expiry outlives runtime catalog %s metadata."
                % role_name
            )
    return roles


def build_timestamp(source_path, root_path, snapshot_path, private_key, output, targets_path=None):
    now = int(time.time())
    source = json.loads(source_path.read_text(encoding="utf-8"))
    versions = source.get("versions")
    expiry = source.get("expires_unix")
    if not isinstance(versions, dict) or not isinstance(expiry, dict):
        raise SystemExit("Runtime catalog source must define versions and expires_unix.")
    root, snapshot, snapshot_bytes, targets, targets_bytes = load_signing_inputs(
        root_path, snapshot_path, targets_path
    )
    roles = verify_timestamp_signing_inputs(
        root, snapshot, targets, targets_bytes, expiry.get("timestamp"), now
    )
    for role_name, signed in roles.items():
        source_version = require_metadata_int(
            versions.get(role_name), "source %s version" % role_name
        )
        if source_version != signed["version"]:
            raise SystemExit(
                "Source %s version does not match signed %s metadata." % (role_name, role_name)
            )
    try:
        staged = {
            "targets": staged_targets_signed(source),
            "snapshot": staged_snapshot_signed(source, targets_bytes),
        }
    except KeyError as error:
        raise SystemExit("Runtime catalog source is missing %s." % error)
    for role_name, expected in staged.items():
        if canonical_bytes(roles[role_name]) != canonical_bytes(expected):
            raise SystemExit(
                "Signed %s metadata does not match the staged catalog source." % role_name
            )
    version = require_metadata_int(versions.get("timestamp"), "source timestamp version")
    require_matching_online_key(root, "timestamp", private_key)
    timestamp = envelope(
        {
            "_type": "timestamp", "spec_version": SPEC_VERSION, "version": version,
            "expires_unix": expiry["timestamp"],
            "meta": {"snapshot.json": meta_reference(roles["snapshot"]["version"], snapshot_bytes)},
        },
        "timestamp", private_key,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(timestamp))


PRODUCTION_ROOT = Path(__file__).resolve().parents[1] / "runtime/catalog/roots/production-v1.json"
BURNED_TIMESTAMP_VERSIONS = frozenset({9})  # Used by prior timestamp-only refresh jobs.


def preflight_renewal(source_path, active_dir, now):
    """Keyless preflight for a planned same-targets renewal.

    Scope: unchanged root and targets (exact active payload and encoding),
    strictly advancing snapshot and timestamp. It reads only public metadata,
    performs no private-key operation and writes nothing. Active snapshot and
    timestamp may be expired; their signatures and links must still verify.
    It does not consult Git history, reservations beyond the burned set, Hub
    state, or the installed runtime cache. Returns the proposed versions/expiries.
    """
    source = json.loads(Path(source_path).read_text(encoding="utf-8"))
    if not isinstance(source, dict) or source.get("activation_status") != "staged_candidate":
        raise SystemExit("Renewal preflight requires a staged_candidate catalog source.")
    versions, expiry = source.get("versions"), source.get("expires_unix")
    if not isinstance(versions, dict) or not isinstance(expiry, dict):
        raise SystemExit("Runtime catalog source must define versions and expires_unix.")
    proposed = {
        "versions": {r: require_metadata_int(versions.get(r), "source %s version" % r)
                     for r in ("root", "targets", "snapshot", "timestamp")},
        "expires_unix": {r: require_metadata_int(expiry.get(r), "source %s expiry" % r)
                         for r in ("root", "targets", "snapshot", "timestamp")},
    }
    require_metadata_int(now, "preflight clock")

    active_dir = Path(active_dir)
    files = {r: (active_dir / (r + ".json")).read_bytes()
             for r in ("root", "timestamp", "snapshot", "targets")}
    active = {r: json.loads(data) for r, data in files.items()}
    verify_generation(
        **active, root_bytes=files["root"], timestamp_bytes=files["timestamp"],
        snapshot_bytes=files["snapshot"], targets_bytes=files["targets"],
    )
    current = {}
    for role in ("root", "targets", "snapshot", "timestamp"):
        signed = active[role]["signed"]
        current[role] = (
            require_metadata_int(signed.get("version"), "active %s version" % role),
            require_metadata_int(signed.get("expires_unix"), "active %s expiry" % role),
        )
    for role in ("root", "targets"):
        if files[role] != encoded(active[role]):
            raise SystemExit("Active %s.json is not in the builder's exact encoding." % role)
        if current[role][1] <= now:
            raise SystemExit("Active %s metadata is expired; renewal cannot reuse it." % role)
        if (proposed["versions"][role], proposed["expires_unix"][role]) != current[role]:
            raise SystemExit("Renewal must keep the active %s version and expiry." % role)
    if files["root"] != PRODUCTION_ROOT.read_bytes():
        raise SystemExit("Active root differs from the pinned production root.")
    if canonical_bytes(source.get("publisher_policies")) != canonical_bytes(
        active["root"]["signed"].get("publisher_policies")
    ):
        raise SystemExit("Source publisher policies do not match the active root.")
    if canonical_bytes(staged_targets_signed(source)) != canonical_bytes(active["targets"]["signed"]):
        raise SystemExit("Staged targets do not equal the active signed targets payload.")
    for role in ("snapshot", "timestamp"):
        if proposed["versions"][role] <= current[role][0]:
            raise SystemExit("Renewal %s version must exceed active version %d."
                             % (role, current[role][0]))
    if proposed["versions"]["timestamp"] in BURNED_TIMESTAMP_VERSIONS:
        raise SystemExit("Timestamp version %d is burned and must never be reused."
                         % proposed["versions"]["timestamp"])
    e = proposed["expires_unix"]
    if not now + TIMESTAMP_MIN_LIFETIME_SECONDS < e["timestamp"] <= now + TIMESTAMP_MAX_LIFETIME_SECONDS:
        raise SystemExit("Timestamp expiry must be more than 7 days and at most 31 days from now.")
    if not e["timestamp"] <= e["snapshot"] <= min(e["targets"], e["root"]):
        raise SystemExit(
            "Renewal expiries must satisfy timestamp <= snapshot <= targets and root.")
    return proposed


def verify_generation(
    root, timestamp, snapshot, targets, previous_dir=None,
    snapshot_bytes=None, targets_bytes=None, timestamp_bytes=None, root_bytes=None,
):
    """Verify one generation, optionally against the previous directory.

    With previous_dir, a role whose version is unchanged must be byte-identical
    to the previous file, as the Runner's activation requires. Pass the exact
    file bytes; a role given only as a parsed value is compared as encoded(),
    which is exact only for files this tool wrote.
    """
    verify_root(root)
    targets_signed = verify_role(root, "targets", targets)
    snapshot_signed = verify_role(root, "snapshot", snapshot)
    timestamp_signed = verify_role(root, "timestamp", timestamp)
    targets_bytes = targets_bytes if targets_bytes is not None else encoded(targets)
    snapshot_bytes = snapshot_bytes if snapshot_bytes is not None else encoded(snapshot)
    verify_meta_reference(
        snapshot_signed, "targets.json", targets_signed["version"], targets_bytes
    )
    verify_meta_reference(
        timestamp_signed, "snapshot.json", snapshot_signed["version"], snapshot_bytes
    )
    if previous_dir:
        previous_bytes = {
            name: (previous_dir / (name + ".json")).read_bytes()
            for name in ("root", "timestamp", "snapshot", "targets")
        }
        previous = {name: json.loads(data) for name, data in previous_bytes.items()}
        verify_root(previous["root"])
        if previous["root"]["signed"] != root["signed"]:
            raise SystemExit("Runtime catalog generation changed root outside root rotation.")
        for name, current, current_bytes in (
            ("root", root, root_bytes), ("timestamp", timestamp, timestamp_bytes),
            ("snapshot", snapshot, snapshot_bytes), ("targets", targets, targets_bytes),
        ):
            old_version = previous[name]["signed"]["version"]
            new_version = current["signed"]["version"]
            if new_version < old_version:
                raise SystemExit("Runtime catalog %s version rolled back." % name)
            if current_bytes is None:
                current_bytes = encoded(current)
            if new_version == old_version and current_bytes != previous_bytes[name]:
                raise SystemExit(
                    "Runtime catalog %s bytes changed without a version bump." % name
                )
    return targets_signed, targets_bytes


def write_trust_projection(root, targets_signed, targets_bytes, output):
    projected_targets = []
    for name, target in sorted(targets_signed["targets"].items()):
        custom = target["custom"]
        projected_targets.append(
            {
                "target_name": name, "runtime_build_id": custom["runtime_build_id"],
                "content_manifest_sha256": custom["content_manifest_sha256"],
                "archive_sha256": target["sha256"], "runtime_family": custom["runtime_family"],
                "runtime_interface": custom["runtime_interface"], "origin": custom["origin"],
                "maturity": custom["maturity"], "support_tier": custom["support_tier"],
                "compatibility_status": custom["compatibility_status"],
                "provenance_strength": custom["provenance_strength"], "publisher": custom["publisher"],
                "validation_assertions": custom["validation_assertions"],
                "revoked": bool(custom.get("revoked", False)),
                "revocation_reason": custom.get("revocation_reason"),
            }
        )
    projection = {
        "catalog_version": "infergrade_runtime_trust_catalog_v1",
        "targets_metadata_version": targets_signed["version"],
        "targets_metadata_sha256": hashlib.sha256(targets_bytes).hexdigest(),
        "root_key_ids": root["signed"]["roles"]["root"]["keyids"],
        "signing_environment": targets_signed.get("signing_environment", "review_candidate"),
        "targets": projected_targets,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(projection))


def assemble_generation(
    root_path, timestamp_path, snapshot_path, targets_path, output_dir,
    trust_projection=None, previous_dir=None,
):
    files = {
        "root": root_path.read_bytes(),
        "timestamp": timestamp_path.read_bytes(),
        "snapshot": snapshot_path.read_bytes(),
        "targets": targets_path.read_bytes(),
    }
    values = {role: json.loads(data) for role, data in files.items()}
    targets_signed, verified_targets_bytes = verify_generation(
        **values, previous_dir=previous_dir,
        root_bytes=files["root"], timestamp_bytes=files["timestamp"],
        snapshot_bytes=files["snapshot"], targets_bytes=files["targets"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for role, data in files.items():
        (output_dir / (role + ".json")).write_bytes(data)
    if trust_projection:
        write_trust_projection(
            values["root"], targets_signed, verified_targets_bytes, trust_projection
        )


def build_online(source_path, root_path, key_dir, output_dir, trust_projection=None):
    with tempfile.TemporaryDirectory() as temporary:
        partial = Path(temporary)
        build_targets_snapshot(
            source_path, root_path, key_dir / "targets.pem", key_dir / "snapshot.pem", partial
        )
        build_timestamp(
            source_path, root_path, partial / "snapshot.json", key_dir / "timestamp.pem",
            partial / "timestamp.json",
        )
        assemble_generation(
            partial / "root.json", partial / "timestamp.json", partial / "snapshot.json",
            partial / "targets.json", output_dir, trust_projection,
        )


def refresh_timestamp(
    root_path, snapshot_path, current_path, private_key, expires_unix, output,
    targets_path=None,
):
    now = int(time.time())
    root, snapshot, snapshot_bytes, targets, targets_bytes = load_signing_inputs(
        root_path, snapshot_path, targets_path
    )
    current = json.loads(current_path.read_text(encoding="utf-8"))
    roles = verify_timestamp_signing_inputs(
        root, snapshot, targets, targets_bytes, expires_unix, now
    )
    current_signed = verify_role(root, "timestamp", current)
    current_version = require_metadata_int(
        current_signed.get("version"), "current timestamp version"
    )
    require_metadata_int(current_signed.get("expires_unix"), "current timestamp expiry")
    require_metadata_int(current_version + 1, "refreshed timestamp version")
    verify_meta_reference(
        current_signed, "snapshot.json", roles["snapshot"]["version"], snapshot_bytes
    )
    require_matching_online_key(root, "timestamp", private_key)
    refreshed = envelope(
        {
            "_type": "timestamp", "spec_version": SPEC_VERSION,
            "version": current_version + 1, "expires_unix": expires_unix,
            "meta": {"snapshot.json": meta_reference(roles["snapshot"]["version"], snapshot_bytes)},
        },
        "timestamp", private_key,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded(refreshed))


def check_expiry(catalog_dir, warning_seconds, critical_seconds):
    now = int(time.time())
    rows = []
    for role in ("root", "timestamp", "snapshot", "targets"):
        value = json.loads((catalog_dir / (role + ".json")).read_text(encoding="utf-8"))
        expires = value["signed"]["expires_unix"]
        remaining = expires - now
        status = "ok"
        if remaining <= critical_seconds:
            status = "critical"
        elif remaining <= warning_seconds:
            status = "warning"
        rows.append({"role": role, "expires_unix": expires, "seconds_remaining": remaining, "status": status})
    print(json.dumps({"checked_unix": now, "roles": rows}, sort_keys=True))
    if any(row["status"] == "critical" for row in rows):
        raise SystemExit("Runtime catalog metadata is inside the critical expiry window.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    init = subparsers.add_parser("init-key", help="create one private key and public descriptor")
    init.add_argument("--key-name", required=True, choices=KEY_NAMES)
    init.add_argument("--private-key", required=True, type=Path)
    init.add_argument("--public-key", required=True, type=Path)
    prepare = subparsers.add_parser("prepare-root", help="create a public-only unsigned root payload")
    prepare.add_argument("--source", required=True, type=Path)
    prepare.add_argument("--public-key", required=True, action="append", type=Path)
    prepare.add_argument("--output", required=True, type=Path)
    sign = subparsers.add_parser("sign-root", help="create one detached root signature")
    sign.add_argument("--payload", required=True, type=Path)
    sign.add_argument("--key-name", required=True, choices=ROOT_KEY_NAMES)
    sign.add_argument("--private-key", required=True, type=Path)
    sign.add_argument("--output", required=True, type=Path)
    assemble = subparsers.add_parser("assemble-root", help="verify and assemble the 2-of-3 root")
    assemble.add_argument("--payload", required=True, type=Path)
    assemble.add_argument("--signature", required=True, action="append", type=Path)
    assemble.add_argument("--output", required=True, type=Path)
    online = subparsers.add_parser(
        "build-online", help="sign routine metadata without root private keys"
    )
    online.add_argument("--source", required=True, type=Path)
    online.add_argument("--root", required=True, type=Path)
    online.add_argument("--key-dir", required=True, type=Path)
    online.add_argument("--output-dir", required=True, type=Path)
    online.add_argument("--trust-projection", type=Path)
    content = subparsers.add_parser(
        "build-targets-snapshot",
        help="sign targets and snapshot with only their two online keys",
    )
    content.add_argument("--source", required=True, type=Path)
    content.add_argument("--root", required=True, type=Path)
    content.add_argument("--targets-private-key", required=True, type=Path)
    content.add_argument("--snapshot-private-key", required=True, type=Path)
    content.add_argument("--output-dir", required=True, type=Path)
    timestamp = subparsers.add_parser(
        "build-timestamp", help="sign timestamp with only the timestamp key"
    )
    timestamp.add_argument("--source", required=True, type=Path)
    timestamp.add_argument("--root", required=True, type=Path)
    timestamp.add_argument("--snapshot", required=True, type=Path)
    timestamp.add_argument("--timestamp-private-key", required=True, type=Path)
    timestamp.add_argument("--output", required=True, type=Path)
    timestamp.add_argument(
        "--targets", type=Path,
        help="signed targets.json (default: targets.json beside --snapshot)",
    )
    generation = subparsers.add_parser(
        "assemble-generation", help="verify and assemble one complete signed generation"
    )
    generation.add_argument("--root", required=True, type=Path)
    generation.add_argument("--timestamp", required=True, type=Path)
    generation.add_argument("--snapshot", required=True, type=Path)
    generation.add_argument("--targets", required=True, type=Path)
    generation.add_argument("--output-dir", required=True, type=Path)
    generation.add_argument("--trust-projection", type=Path)
    generation.add_argument("--previous-dir", type=Path)
    refresh = subparsers.add_parser(
        "refresh-timestamp", help="increment and refresh timestamp without content-role keys"
    )
    refresh.add_argument("--root", required=True, type=Path)
    refresh.add_argument("--snapshot", required=True, type=Path)
    refresh.add_argument("--current-timestamp", required=True, type=Path)
    refresh.add_argument("--timestamp-private-key", required=True, type=Path)
    refresh.add_argument("--expires-unix", required=True, type=int)
    refresh.add_argument("--output", required=True, type=Path)
    refresh.add_argument(
        "--targets", type=Path,
        help="signed targets.json (default: targets.json beside --snapshot)",
    )
    expiry = subparsers.add_parser(
        "check-expiry", help="report metadata expiry and fail inside the critical window"
    )
    expiry.add_argument("--catalog-dir", required=True, type=Path)
    expiry.add_argument("--warning-seconds", type=int, default=14 * 24 * 60 * 60)
    expiry.add_argument("--critical-seconds", type=int, default=7 * 24 * 60 * 60)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    if args.command == "init-key":
        private_key = require_external_path(repo_root, args.private_key)
        create_key(args.key_name, private_key, args.public_key.resolve())
    elif args.command == "prepare-root":
        prepare_root(args.source, args.public_key, args.output)
    elif args.command == "sign-root":
        sign_root(
            args.payload,
            args.key_name,
            require_external_path(repo_root, args.private_key),
            args.output,
        )
    elif args.command == "assemble-root":
        assemble_root(args.payload, args.signature, args.output)
    elif args.command == "build-online":
        build_online(
            args.source, args.root, require_external_path(repo_root, args.key_dir),
            args.output_dir, args.trust_projection,
        )
    elif args.command == "build-targets-snapshot":
        build_targets_snapshot(
            args.source,
            args.root,
            require_external_path(repo_root, args.targets_private_key),
            require_external_path(repo_root, args.snapshot_private_key),
            args.output_dir,
        )
    elif args.command == "build-timestamp":
        build_timestamp(
            args.source,
            args.root,
            args.snapshot,
            require_external_path(repo_root, args.timestamp_private_key),
            args.output,
            args.targets,
        )
    elif args.command == "assemble-generation":
        assemble_generation(
            args.root,
            args.timestamp,
            args.snapshot,
            args.targets,
            args.output_dir,
            args.trust_projection,
            args.previous_dir,
        )
    elif args.command == "refresh-timestamp":
        refresh_timestamp(
            args.root,
            args.snapshot,
            args.current_timestamp,
            require_external_path(repo_root, args.timestamp_private_key),
            args.expires_unix,
            args.output,
            args.targets,
        )
    elif args.command == "check-expiry":
        if args.critical_seconds < 0 or args.warning_seconds < args.critical_seconds:
            raise SystemExit("Expiry windows must be non-negative and warning >= critical.")
        check_expiry(args.catalog_dir, args.warning_seconds, args.critical_seconds)


if __name__ == "__main__":
    main()
