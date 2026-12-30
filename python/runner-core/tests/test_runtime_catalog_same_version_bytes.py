"""Same-version roles must be byte-identical to the previous generation.

Mirrors the Runner activation rule (per-role SHA-256 of raw file bytes). Uses
the checked-in public production metadata (verified with its public keys only)
and stub-signed synthetic metadata for version increments. No private keys.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import hmac
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "build_runtime_catalog_same_version", REPO_ROOT / "scripts/build_runtime_catalog.py"
)
CATALOG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CATALOG)
SIGNED = REPO_ROOT / "runtime/catalog/signed"
ROLES = ("root", "timestamp", "snapshot", "targets")


def _stub_sig(name, payload):
    return (hmac.new(name.encode(), payload, "sha256").digest() * 2).hex()


def _stub_public(name):
    return hashlib.sha256(b"stub:" + name.encode()).hexdigest()


class SameVersionBytesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)

    def copy_generation(self, source, name):
        target = self.work / name
        target.mkdir()
        for role in ROLES:
            shutil.copyfile(source / (role + ".json"), target / (role + ".json"))
        return target

    def assemble(self, current, previous, **kwargs):
        output = self.work / ("out-" + current.name)
        CATALOG.assemble_generation(
            *(current / (role + ".json") for role in ROLES), output,
            previous_dir=previous, **kwargs)
        return output

    # Checked-in production generation 8, real Ed25519 verification ----------
    def test_checked_in_generation_same_byte_replay_is_accepted(self):
        output = self.assemble(self.copy_generation(SIGNED, "replay"), SIGNED,
                               trust_projection=self.work / "projection.json")
        for role in ROLES:
            self.assertEqual((output / (role + ".json")).read_bytes(),
                             (SIGNED / (role + ".json")).read_bytes())

    def test_assembly_publishes_the_bytes_it_verified(self):
        current = self.copy_generation(SIGNED, "changed-after-read")
        original = CATALOG.verify_generation

        def verify_then_change(*args, **kwargs):
            verified = original(*args, **kwargs)
            for role in ROLES:
                (current / (role + ".json")).write_bytes(b"changed")
            return verified

        with mock.patch.object(CATALOG, "verify_generation", side_effect=verify_then_change):
            output = self.assemble(current, SIGNED)
        for role in ROLES:
            filename = role + ".json"
            self.assertEqual((output / filename).read_bytes(), (SIGNED / filename).read_bytes())

    def test_checked_in_generation_newline_only_change_is_refused_for_each_role(self):
        for role in ROLES:
            with self.subTest(role):
                current = self.copy_generation(SIGNED, "newline-" + role)
                path = current / (role + ".json")
                path.write_bytes(path.read_bytes() + b"\n")
                # Still parses to the same value with valid signatures; only
                # the referenced files fail linkage, so expect either refusal.
                with self.assertRaisesRegex(
                    SystemExit,
                    "%s bytes changed without a version bump|%s.json reference" % (role, role),
                ):
                    self.assemble(current, SIGNED,
                                  trust_projection=self.work / ("p-%s.json" % role))
                self.assertFalse((self.work / ("out-" + current.name)).exists())
                self.assertFalse((self.work / ("p-%s.json" % role)).exists())

    def test_timestamp_and_root_newline_reach_the_byte_rule(self):
        # timestamp.json and root.json are not referenced by any meta entry, so
        # only the same-version byte rule can catch them (the Codex replay).
        for role in ("timestamp", "root"):
            with self.subTest(role):
                current = self.copy_generation(SIGNED, "byte-rule-" + role)
                path = current / (role + ".json")
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaisesRegex(
                    SystemExit, "%s bytes changed without a version bump" % role
                ):
                    self.assemble(current, SIGNED)

    # Synthetic stub-signed generations for increments ---------------------
    def stub_generation(self, name, versions, root=None):
        """Write a stub-signed generation; versions maps role -> version."""
        keys = {n: {"keyid": n, "keytype": "ed25519", "public_key_hex": _stub_public(n)}
                for n in CATALOG.KEY_NAMES}
        root_signed = root or {
            "_type": "root", "spec_version": CATALOG.SPEC_VERSION, "version": 1,
            "expires_unix": 2000000000, "keys": keys,
            "roles": {"root": {"keyids": list(CATALOG.ROOT_KEY_NAMES), "threshold": 2},
                      **{r: {"keyids": [r], "threshold": 1}
                         for r in ("timestamp", "snapshot", "targets")}},
            "publisher_policies": {},
        }

        def envelope(signers, signed):
            payload = CATALOG.canonical_bytes(signed)
            return {"signed": signed,
                    "signatures": [{"keyid": s, "sig_hex": _stub_sig(s, payload)}
                                   for s in signers]}

        targets = CATALOG.encoded(envelope(["targets"], {
            "_type": "targets", "spec_version": CATALOG.SPEC_VERSION,
            "version": versions["targets"], "expires_unix": 1900000000, "targets": {}}))
        snapshot = CATALOG.encoded(envelope(["snapshot"], {
            "_type": "snapshot", "spec_version": CATALOG.SPEC_VERSION,
            "version": versions["snapshot"], "expires_unix": 1900000000,
            "meta": {"targets.json": CATALOG.meta_reference(versions["targets"], targets)}}))
        timestamp = CATALOG.encoded(envelope(["timestamp"], {
            "_type": "timestamp", "spec_version": CATALOG.SPEC_VERSION,
            "version": versions["timestamp"], "expires_unix": versions.get("expires", 1890000000),
            "meta": {"snapshot.json": CATALOG.meta_reference(versions["snapshot"], snapshot)}}))
        directory = self.work / name
        directory.mkdir()
        for role, data in (("root", CATALOG.encoded(envelope(["root-1", "root-2"], root_signed))),
                           ("timestamp", timestamp), ("snapshot", snapshot),
                           ("targets", targets)):
            (directory / (role + ".json")).write_bytes(data)
        return directory

    def stubbed(self):
        names = {_stub_public(n): n for n in CATALOG.KEY_NAMES}
        return mock.patch.object(
            CATALOG, "verify_signature",
            lambda key, payload, sig: key in names and hmac.compare_digest(
                _stub_sig(names[key], payload), sig))

    def test_increased_versions_remain_valid_and_rollback_still_refused(self):
        with self.stubbed():
            v8 = {"timestamp": 8, "snapshot": 8, "targets": 8}
            previous = self.stub_generation("prev", v8)
            for label, versions in (
                ("timestamp-only", {**v8, "timestamp": 9, "expires": 1891000000}),
                ("all-online-roles", {"timestamp": 10, "snapshot": 9, "targets": 9}),
            ):
                with self.subTest(label):
                    self.assemble(self.stub_generation(label, versions), previous)
            current = self.stub_generation("rollback", {**v8, "timestamp": 7})
            with self.assertRaisesRegex(SystemExit, "timestamp version rolled back"):
                self.assemble(current, previous)

    def test_same_version_different_signed_content_still_refused(self):
        with self.stubbed():
            previous = self.stub_generation("prev", {"timestamp": 9, "snapshot": 8, "targets": 8})
            current = self.stub_generation(
                "equivocation", {"timestamp": 9, "snapshot": 8, "targets": 8,
                                 "expires": 1891000000})
            with self.assertRaisesRegex(SystemExit, "timestamp bytes changed without"):
                self.assemble(current, previous)

    def test_root_change_outside_rotation_still_refused(self):
        with self.stubbed():
            previous = self.stub_generation("prev", {"timestamp": 8, "snapshot": 8, "targets": 8})
            root = json.loads((previous / "root.json").read_text())["signed"]
            root["expires_unix"] += 1
            current = self.stub_generation(
                "root-change", {"timestamp": 9, "snapshot": 8, "targets": 8}, root=root)
            with self.assertRaisesRegex(SystemExit, "changed root outside root rotation"):
                self.assemble(current, previous)

    # Direct verify_generation callers ---------------------------------------
    def test_direct_verify_generation_scope(self):
        values = {r: json.loads((SIGNED / (r + ".json")).read_text()) for r in ROLES}
        args = [values[r] for r in ("root", "timestamp", "snapshot", "targets")]
        # Parsed values only: compared as encoded(); exact for tool-written files.
        CATALOG.verify_generation(*args, previous_dir=SIGNED)
        raw = (SIGNED / "timestamp.json").read_bytes()
        with self.assertRaisesRegex(SystemExit, "timestamp bytes changed without"):
            CATALOG.verify_generation(*args, previous_dir=SIGNED, timestamp_bytes=raw + b"\n")
        CATALOG.verify_generation(*args, previous_dir=SIGNED, timestamp_bytes=raw)


if __name__ == "__main__":
    unittest.main()
