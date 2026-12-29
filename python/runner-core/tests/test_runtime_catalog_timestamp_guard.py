"""Shared pre-sign validation for build_timestamp and refresh_timestamp.

Runs the real scripts/build_runtime_catalog.py with a synthetic HMAC signer in
place of OpenSSL (no keys, placeholder key files are never read) and a fixed
mocked clock. Refusals must happen before any key operation or output write.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import hashlib
import hmac
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "build_runtime_catalog_ts_guard", REPO_ROOT / "scripts/build_runtime_catalog.py"
)
CATALOG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CATALOG)

DAY = 24 * 60 * 60
NOW = 1797000000
GOOD = NOW + 21 * DAY
U64 = 2 ** 64 - 1
DELETE = object()


def _secret(name):
    return hashlib.sha256(b"synthetic-test-signer:" + name.encode()).digest()


def _public(name):
    return hashlib.sha256(b"public:" + _secret(name)).hexdigest()


def _sig(name, payload):
    return (hmac.new(_secret(name), payload, "sha256").digest() * 2).hex()


PUBLIC_TO_NAME = {_public(n): n for n in CATALOG.KEY_NAMES}


def fake_verify(public_key, payload, signature_hex):
    name = PUBLIC_TO_NAME.get(public_key)
    return name is not None and hmac.compare_digest(_sig(name, payload), signature_hex)


def edit(role_name, path, value):
    """Return a write_generation mutate hook setting signed[path...] = value."""
    def hook(role, signed):
        if role == role_name:
            node = signed
            for part in path[:-1]:
                node = node[part]
            if value is DELETE:
                node.pop(path[-1], None)
            else:
                node[path[-1]] = value(node[path[-1]]) if callable(value) else value
    return hook


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        (self.work / "keys").mkdir()
        for name in CATALOG.KEY_NAMES:
            (self.work / "keys" / (name + ".pem")).write_text("placeholder, never read\n")
        self.public_key_hex = mock.Mock(side_effect=lambda p: _public(Path(p).stem))
        self.sign_bytes = mock.Mock(side_effect=lambda p, b: _sig(Path(p).stem, b))
        for patcher in (
            mock.patch.object(CATALOG, "public_key_hex", self.public_key_hex),
            mock.patch.object(CATALOG, "sign_bytes", self.sign_bytes),
            mock.patch.object(CATALOG, "verify_signature", fake_verify),
            mock.patch.object(CATALOG.time, "time", return_value=float(NOW)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.counter = 0

    def key(self, name):
        return self.work / "keys" / (name + ".pem")

    @staticmethod
    def sign(signer, signed):
        return {"signed": signed, "signatures": [
            {"keyid": signer, "sig_hex": _sig(signer, CATALOG.canonical_bytes(signed))}]}

    @staticmethod
    def source_value(**changes):
        """A staged source; keys are 'field' or 'section.field'."""
        value = {
            "versions": {"root": 1, "timestamp": 9, "snapshot": 8, "targets": 8},
            "expires_unix": {"root": NOW + 3650 * DAY, "timestamp": GOOD,
                             "snapshot": NOW + 60 * DAY, "targets": NOW + 300 * DAY},
            "signing_environment": "production",
            "publisher_policies": {},
            "targets": {"infergrade/a": {"length": 1, "sha256": "0" * 64}},
        }
        for dotted, replacement in changes.items():
            node, field = value, dotted
            if "." in dotted:
                section, field = dotted.split(".")
                node = value[section]
            if replacement is DELETE:
                node.pop(field, None)
            else:
                node[field] = replacement
        return value

    def write_generation(self, source=None, mutate=None, timestamp_version=8):
        """Sign root/targets/snapshot from `source` exactly as the builder does.

        `mutate(role, signed)` edits a payload before it is signed; later
        references are computed from the (possibly mutated) bytes.
        """
        source = source or self.source_value()
        mutate = mutate or (lambda role, signed: None)
        self.counter += 1
        directory = self.work / ("gen%d" % self.counter)
        directory.mkdir()
        root_signed = {
            "_type": "root", "spec_version": CATALOG.SPEC_VERSION,
            "version": source["versions"]["root"],
            "expires_unix": source["expires_unix"]["root"],
            "keys": {n: {"keyid": n, "keytype": "ed25519", "public_key_hex": _public(n)}
                     for n in CATALOG.KEY_NAMES},
            "roles": {"root": {"keyids": list(CATALOG.ROOT_KEY_NAMES), "threshold": 2},
                      **{r: {"keyids": [r], "threshold": 1}
                         for r in ("timestamp", "snapshot", "targets")}},
            "publisher_policies": {},
        }
        mutate("root", root_signed)
        root_payload = CATALOG.canonical_bytes(root_signed)
        root = {"signed": root_signed, "signatures": [
            {"keyid": n, "sig_hex": _sig(n, root_payload)} for n in ("root-1", "root-2")]}
        targets_signed = CATALOG.staged_targets_signed(source)
        mutate("targets", targets_signed)
        targets_bytes = CATALOG.encoded(self.sign("targets", targets_signed))
        snapshot_signed = {
            **CATALOG.staged_snapshot_signed(source, targets_bytes),
            "meta": {"targets.json": CATALOG.meta_reference(
                targets_signed["version"], targets_bytes)},
        }
        mutate("snapshot", snapshot_signed)
        snapshot_bytes = CATALOG.encoded(self.sign("snapshot", snapshot_signed))
        timestamp_signed = {
            "_type": "timestamp", "spec_version": CATALOG.SPEC_VERSION,
            "version": timestamp_version, "expires_unix": NOW - DAY,
            "meta": {"snapshot.json": CATALOG.meta_reference(
                snapshot_signed["version"], snapshot_bytes)},
        }
        mutate("timestamp", timestamp_signed)
        (directory / "root.json").write_bytes(CATALOG.encoded(root))
        (directory / "targets.json").write_bytes(targets_bytes)
        (directory / "snapshot.json").write_bytes(snapshot_bytes)
        (directory / "timestamp.json").write_bytes(
            CATALOG.encoded(self.sign("timestamp", timestamp_signed)))
        return directory

    def write_source(self, source):
        self.counter += 1
        path = self.work / ("source%d.json" % self.counter)
        path.write_text(json.dumps(source))
        return path

    def refresh(self, directory, expires_unix=GOOD, targets_path=None):
        output = self.work / "out" / "refresh.json"
        CATALOG.refresh_timestamp(
            directory / "root.json", directory / "snapshot.json",
            directory / "timestamp.json", self.key("timestamp"), expires_unix, output,
            targets_path)
        return output

    def build(self, directory, source, targets_path=None):
        output = self.work / "out" / "build.json"
        CATALOG.build_timestamp(
            self.write_source(source), directory / "root.json",
            directory / "snapshot.json", self.key("timestamp"), output, targets_path)
        return output

    def assert_refused(self, call, pattern, exception=SystemExit):
        self.public_key_hex.reset_mock()
        self.sign_bytes.reset_mock()
        with self.assertRaisesRegex(exception, pattern):
            call()
        self.public_key_hex.assert_not_called()
        self.sign_bytes.assert_not_called()
        self.assertFalse((self.work / "out").exists())


class AcceptedTests(Base):
    def test_refresh_and_build_sign_and_assemble(self):
        directory = self.write_generation()
        for name, call, version in (
            ("refresh", lambda: self.refresh(directory), 9),
            ("build", lambda: self.build(
                directory, self.source_value(**{"versions.timestamp": 10})), 10),
        ):
            with self.subTest(name):
                output = call()
                signed = json.loads(output.read_text())["signed"]
                self.assertEqual((signed["version"], signed["expires_unix"]), (version, GOOD))
                self.assertEqual(self.sign_bytes.call_count, 1)
                self.sign_bytes.reset_mock()
                CATALOG.assemble_generation(
                    directory / "root.json", output, directory / "snapshot.json",
                    directory / "targets.json", self.work / ("assembled-" + name),
                    previous_dir=directory)
                output.unlink()

    def test_window_and_validity_edges(self):
        edge = NOW + 10 * DAY
        for label, changes, expires in (
            ("min+1s", {}, NOW + 7 * DAY + 1),
            ("max", {}, NOW + 31 * DAY),
            ("equal-to-root-snapshot-targets", {"expires_unix.root": edge,
                                                "expires_unix.snapshot": edge,
                                                "expires_unix.targets": edge}, edge),
        ):
            with self.subTest(label):
                source = self.source_value(**changes)
                directory = self.write_generation(source)
                self.refresh(directory, expires).unlink()
                source["expires_unix"]["timestamp"] = expires
                self.build(directory, source).unlink()

    def test_review_candidate_default_matches_when_source_omits_environment(self):
        source = self.source_value(signing_environment=DELETE)
        directory = self.write_generation(source)
        targets = json.loads((directory / "targets.json").read_text())
        self.assertEqual(targets["signed"]["signing_environment"], "review_candidate")
        self.build(directory, source)

    def test_release_workflow_path_with_sibling_targets(self):
        seed = self.write_generation()
        source_path = self.write_source(self.source_value(**{
            "versions.snapshot": 9, "versions.targets": 9, "versions.timestamp": 10}))
        partial = self.work / "runtime-catalog-partial"
        CATALOG.build_targets_snapshot(source_path, seed / "root.json", self.key("targets"),
                                       self.key("snapshot"), partial)
        CATALOG.build_timestamp(source_path, partial / "root.json", partial / "snapshot.json",
                                self.key("timestamp"), partial / "timestamp.json")
        generation = self.work / "runtime-catalog-generation"
        CATALOG.assemble_generation(
            partial / "root.json", partial / "timestamp.json", partial / "snapshot.json",
            partial / "targets.json", generation, previous_dir=seed)
        with mock.patch("builtins.print"):
            CATALOG.check_expiry(generation, 1209600, 604800)

    def test_unchanged_cli_and_explicit_targets(self):
        source = self.source_value()
        directory = self.write_generation(source)
        moved = self.work / "moved-targets.json"
        moved.write_bytes((directory / "targets.json").read_bytes())
        common = ["--root", str(directory / "root.json"),
                  "--snapshot", str(directory / "snapshot.json"),
                  "--timestamp-private-key", str(self.key("timestamp"))]
        for label, argv in (
            ("refresh", ["refresh-timestamp", *common, "--current-timestamp",
                         str(directory / "timestamp.json"), "--expires-unix", str(GOOD)]),
            ("build", ["build-timestamp", *common, "--source", str(self.write_source(source))]),
        ):
            for extra in ([], ["--targets", str(moved)]):
                with self.subTest(label, explicit_targets=bool(extra)):
                    output = self.work / "cli.json"
                    with mock.patch.object(
                        sys, "argv", ["x", *argv, "--output", str(output), *extra]
                    ):
                        CATALOG.main()
                    self.assertTrue(output.exists())
                    output.unlink()


class SharedRefusalTests(Base):
    """Every case is refused by both refresh_timestamp and build_timestamp."""

    def check(self, pattern, source=None, expires=GOOD, mutate=None, after=None,
              exception=SystemExit):
        source = source or self.source_value()
        directory = self.write_generation(source, mutate=mutate)
        if after:
            after(directory)
        build_source = copy.deepcopy(source)
        build_source["expires_unix"]["timestamp"] = expires
        self.assert_refused(lambda: self.refresh(directory, expires), pattern, exception)
        self.assert_refused(lambda: self.build(directory, build_source), pattern, exception)

    def test_lifetime_window(self):
        for expires, pattern in (
            (NOW - 1, "more than 7 days"), (NOW + DAY, "more than 7 days"),
            (NOW + 7 * DAY, "more than 7 days"), (NOW + 31 * DAY + 1, "at most 31 days"),
            (1900000000, "at most 31 days"),
        ):
            with self.subTest(offset=expires - NOW):
                self.check(pattern, expires=expires)

    def test_expired_or_outlived_metadata(self):
        edge = NOW + 10 * DAY
        for role in ("root", "snapshot", "targets"):
            with self.subTest(role, case="expired"):
                self.check("%s metadata is expired" % role,
                           self.source_value(**{"expires_unix." + role: NOW}))
            with self.subTest(role, case="outlived"):
                self.check("outlives runtime catalog %s" % role,
                           self.source_value(**{"expires_unix." + role: edge}),
                           expires=edge + 1)

    def test_role_integers_must_be_u64(self):
        for role, field, label in (("root", "version", "version"),
                                   ("targets", "version", "version"),
                                   ("targets", "expires_unix", "expiry"),
                                   ("snapshot", "expires_unix", "expiry")):
            for bad in (True, 8.0, U64 + 1):
                with self.subTest(role=role, field=field, bad=bad):
                    # verify_role already rejects floats; strict check adds bool/u64.
                    self.check("%s %s must be an integer in the u64 range|"
                               "Invalid runtime catalog %s payload" % (role, label, role),
                               mutate=edit(role, [field], bad))

    def test_proposed_expiry_type(self):
        for bad in (float(GOOD), True, str(GOOD)):
            with self.subTest(bad=bad):
                self.check("proposed timestamp expiry", expires=bad)

    def test_inexact_snapshot_to_targets_reference(self):
        for field, bad in (("version", float), ("length", float), ("version", lambda v: True),
                           ("version", lambda v: v - 1), ("extra", 1), ("sha256", DELETE)):
            with self.subTest(field=field, bad=getattr(bad, "__name__", bad)):
                self.check("targets.json reference does not match",
                           mutate=edit("snapshot", ["meta", "targets.json", field], bad))

    def test_role_file_tampering(self):
        def reserialized_targets(d):
            (d / "targets.json").write_text(
                json.dumps(json.loads((d / "targets.json").read_text())))

        def wrong_role_type(d):
            (d / "targets.json").write_bytes((d / "snapshot.json").read_bytes())

        def tampered_snapshot(d):
            value = json.loads((d / "snapshot.json").read_text())
            value["signed"]["expires_unix"] += 1
            (d / "snapshot.json").write_bytes(CATALOG.encoded(value))

        def missing_targets(d):
            (d / "targets.json").unlink()

        for after, pattern, exception in (
            (reserialized_targets, "targets.json reference does not match", SystemExit),
            (wrong_role_type, "Invalid runtime catalog targets payload", SystemExit),
            (tampered_snapshot, "snapshot signature threshold was not met", SystemExit),
            (missing_targets, "targets.json", FileNotFoundError),
        ):
            with self.subTest(after.__name__):
                self.check(pattern, after=after, exception=exception)

    def test_production_shaped_dates(self):
        directory = self.write_generation(self.source_value(**{
            "expires_unix.root": 1942272000, "expires_unix.snapshot": 1792454400,
            "expires_unix.targets": 1816041600}))
        aug12, dec13 = 1786524060, 1797196500
        with mock.patch.object(CATALOG.time, "time", return_value=float(aug12)):
            self.refresh(directory, aug12 + 21 * DAY).unlink()
        (self.work / "out").rmdir()
        with mock.patch.object(CATALOG.time, "time", return_value=float(dec13)):
            self.assert_refused(lambda: self.refresh(directory, dec13 + 21 * DAY),
                                "snapshot metadata is expired")


class BuildSourceTests(Base):
    """Signed snapshot/targets must equal what the staged source would produce."""

    def test_source_disagrees_with_signed_metadata(self):
        directory = self.write_generation()
        for dotted, bad, pattern in (
            ("versions.snapshot", 9, "Source snapshot version does not match signed snapshot"),
            ("versions.targets", 7, "Source targets version does not match"),
            ("versions.root", 2, "Source root version does not match"),
            ("expires_unix.snapshot", NOW + 59 * DAY, "Signed snapshot metadata does not match"),
            ("expires_unix.targets", NOW + 299 * DAY, "Signed targets metadata does not match"),
            ("signing_environment", "altered", "Signed targets metadata does not match"),
            ("signing_environment", DELETE, "Signed targets metadata does not match"),
            ("targets", {}, "Signed targets metadata does not match"),
            ("targets", DELETE, "source is missing 'targets'"),
            ("versions.timestamp", True, "source timestamp version must be an integer"),
            ("versions.timestamp", 9.0, "source timestamp version must be an integer"),
            ("versions.timestamp", "9", "source timestamp version must be an integer"),
            ("versions.timestamp", 0, "source timestamp version must be an integer"),
            ("versions.timestamp", U64 + 1, "source timestamp version must be an integer"),
            ("versions.timestamp", DELETE, "source timestamp version must be an integer"),
            ("versions.snapshot", True, "source snapshot version must be an integer"),
        ):
            with self.subTest(dotted, bad=bad if bad is not DELETE else "deleted"):
                self.assert_refused(
                    lambda: self.build(directory, self.source_value(**{dotted: bad})), pattern)

    def test_source_without_sections(self):
        directory = self.write_generation()
        self.assert_refused(lambda: self.build(directory, {"versions": {}}),
                            "must define versions and expires_unix")


class RefreshOnlyTests(Base):
    def test_current_timestamp_checks(self):
        for label, kwargs, pattern in (
            ("bool version", dict(timestamp_version=True), "current timestamp version"),
            ("u64 overflow", dict(timestamp_version=U64), "refreshed timestamp version"),
            ("float link", dict(mutate=edit("timestamp", ["meta", "snapshot.json", "version"],
                                            float)), "snapshot.json reference does not match"),
            ("float length link", dict(mutate=edit(
                "timestamp", ["meta", "snapshot.json", "length"], float)),
             "snapshot.json reference does not match"),
            ("other snapshot", dict(mutate=edit("timestamp", ["meta", "snapshot.json", "sha256"],
                                                "0" * 64)),
             "snapshot.json reference does not match"),
        ):
            with self.subTest(label):
                directory = self.write_generation(**kwargs)
                self.assert_refused(lambda: self.refresh(directory), pattern)


if __name__ == "__main__":
    unittest.main()
