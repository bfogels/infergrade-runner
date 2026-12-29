"""Keyless preflight for a planned same-targets renewal.

Uses the checked-in public production generation (verified with its public
keys through OpenSSL) and a fixed clock. No private keys; every private-key
entry point is replaced by a tripwire that fails the test if touched.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "build_runtime_catalog_renewal", REPO_ROOT / "scripts/build_runtime_catalog.py"
)
CATALOG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CATALOG)

SIGNED = REPO_ROOT / "runtime/catalog/signed"
ACTIVE = {
    role: json.loads((SIGNED / f"{role}.json").read_bytes())["signed"]["version"]
    for role in ("root", "targets", "snapshot", "timestamp")
}
DAY = 24 * 60 * 60
NOW = 1797196500  # 2026-12-13T21:15:00Z: v8 timestamp and snapshot already expired
U64 = 2 ** 64 - 1
DELETE = object()
PRIVATE_KEY_OPERATIONS = (
    "public_key_hex", "sign_bytes", "require_matching_online_key", "envelope",
    "create_key", "run_openssl",
)


class RenewalPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.tripwires = {}
        for name in PRIVATE_KEY_OPERATIONS:
            tripwire = mock.Mock(side_effect=AssertionError("private-key path: " + name))
            patcher = mock.patch.object(CATALOG, name, tripwire)
            patcher.start()
            self.addCleanup(patcher.stop)
            self.tripwires[name] = tripwire
        self.addCleanup(self.assert_no_private_key_operation)

    def assert_no_private_key_operation(self):
        for name, tripwire in self.tripwires.items():
            self.assertEqual(tripwire.call_count, 0, name)

    def staged(self, **changes):
        source = json.loads((REPO_ROOT / "runtime/catalog/catalog-source.json").read_text())
        source["activation_status"] = "staged_candidate"
        source["versions"].update(snapshot=ACTIVE["snapshot"] + 1,
                                  timestamp=max(10, ACTIVE["timestamp"] + 1))
        source["expires_unix"].update({"snapshot": NOW + 60 * DAY, "timestamp": NOW + 21 * DAY})
        for dotted, value in changes.items():
            node, field = source, dotted
            if "." in dotted:
                section, field = dotted.split(".", 1)
                node = source[section]
            if value is DELETE:
                node.pop(field, None)
            else:
                node[field] = value(node[field]) if callable(value) else value
        return source

    def run_preflight(self, source, active=SIGNED, now=NOW):
        path = self.work / "source.json"
        path.write_text(json.dumps(source) if not isinstance(source, str) else source)
        before = sorted(p.name for p in self.work.iterdir())
        try:
            return CATALOG.preflight_renewal(path, active, now)
        finally:
            self.assertEqual(sorted(p.name for p in self.work.iterdir()), before)

    def active_copy(self, mutate):
        directory = self.work / "active"
        if directory.exists():
            shutil.rmtree(directory)
        shutil.copytree(SIGNED, directory)
        mutate(directory)
        return directory

    def assert_refused(self, pattern, source=None, active=SIGNED, now=NOW,
                       exception=SystemExit):
        with self.assertRaisesRegex(exception, pattern):
            self.run_preflight(source if source is not None else self.staged(), active, now)

    # Accepted ---------------------------------------------------------------
    def test_renewal_keeps_current_targets_and_advances_both_online_roles(self):
        result = self.run_preflight(self.staged())
        versions = result["versions"]
        self.assertEqual(versions, {
            "root": 1, "targets": 8, "snapshot": ACTIVE["snapshot"] + 1,
            "timestamp": max(10, ACTIVE["timestamp"] + 1),
        })
        self.assertEqual(result["expires_unix"]["timestamp"], NOW + 21 * DAY)

    def test_window_and_ordering_edges_are_accepted(self):
        targets_expiry = json.loads((SIGNED / "targets.json").read_text())["signed"]["expires_unix"]
        for label, changes in (
            ("timestamp min+1s", {"expires_unix.timestamp": NOW + 7 * DAY + 1}),
            ("timestamp max", {"expires_unix.timestamp": NOW + 31 * DAY}),
            ("timestamp == snapshot", {"expires_unix.snapshot": NOW + 21 * DAY}),
            ("snapshot == targets", {"expires_unix.snapshot": targets_expiry}),
            ("larger versions", {"versions.snapshot": ACTIVE["snapshot"] + 4, "versions.timestamp": ACTIVE["timestamp"] + 12}),
        ):
            with self.subTest(label):
                self.run_preflight(self.staged(**changes))

    # Source refusals --------------------------------------------------------
    def test_source_shape_and_status(self):
        for label, source, pattern in (
            ("active status", self.staged(activation_status="active"), "staged_candidate"),
            ("no status", self.staged(activation_status=DELETE), "staged_candidate"),
            ("not an object", "[]", "staged_candidate"),
            ("no versions", self.staged(versions=DELETE), "define versions and expires_unix"),
            ("no expiries", self.staged(expires_unix=DELETE), "define versions and expires_unix"),
        ):
            with self.subTest(label):
                self.assert_refused(pattern, source)

    def test_numeric_types_for_every_source_field(self):
        for section, label in (("versions", "version"), ("expires_unix", "expiry")):
            for role in ("root", "targets", "snapshot", "timestamp"):
                for bad in (True, 9.0, "9", 0, U64 + 1, DELETE):
                    with self.subTest(section=section, role=role, bad=bad):
                        self.assert_refused(
                            "source %s %s must be an integer" % (role, label),
                            self.staged(**{"%s.%s" % (section, role): bad}))

    def test_clock_type(self):
        for bad in (float(NOW), True, 0):
            with self.subTest(bad=bad):
                self.assert_refused("preflight clock", now=bad)

    def test_root_and_targets_must_be_exactly_unchanged(self):
        for dotted, value, pattern in (
            ("versions.root", 2, "keep the active root version and expiry"),
            ("expires_unix.root", lambda v: v - 1, "keep the active root version and expiry"),
            ("versions.targets", 9, "keep the active targets version and expiry"),
            ("expires_unix.targets", lambda v: v + 1, "keep the active targets version"),
            ("signing_environment", "review_candidate", "Staged targets do not equal"),
            ("signing_environment", DELETE, "Staged targets do not equal"),
            ("targets", lambda t: {**t, "infergrade/new": {}}, "Staged targets do not equal"),
            ("targets", lambda t: dict(list(t.items())[1:]), "Staged targets do not equal"),
            ("publisher_policies", {}, "publisher policies do not match"),
        ):
            with self.subTest(dotted, value=getattr(value, "__name__", value)):
                self.assert_refused(pattern, self.staged(**{dotted: value}))

    def test_snapshot_and_timestamp_must_advance_and_skip_burned_9(self):
        for changes, pattern in (
            ({"versions.snapshot": ACTIVE["snapshot"]}, "snapshot version must exceed active version"),
            ({"versions.snapshot": 7}, "snapshot version must exceed"),
            ({"versions.timestamp": ACTIVE["timestamp"]}, "timestamp version must exceed active version"),
            ({"versions.timestamp": 9}, "Timestamp version 9 is burned|timestamp version must exceed"),
        ):
            with self.subTest(changes):
                self.assert_refused(pattern, self.staged(**changes))

    def test_expiry_relationships(self):
        targets_expiry = json.loads((SIGNED / "targets.json").read_text())["signed"]["expires_unix"]
        for label, changes, pattern in (
            ("timestamp exactly 7d", {"expires_unix.timestamp": NOW + 7 * DAY}, "more than 7 days"),
            ("timestamp past", {"expires_unix.timestamp": NOW - 1}, "more than 7 days"),
            ("timestamp > 31d", {"expires_unix.timestamp": NOW + 31 * DAY + 1}, "at most 31 days"),
            ("timestamp > snapshot", {"expires_unix.snapshot": NOW + 20 * DAY},
             "timestamp <= snapshot <= targets"),
            ("snapshot > targets", {"expires_unix.snapshot": targets_expiry + 1},
             "timestamp <= snapshot <= targets"),
        ):
            with self.subTest(label):
                self.assert_refused(pattern, self.staged(**changes))

    def test_root_or_targets_expired_at_the_clock(self):
        targets_expiry = json.loads((SIGNED / "targets.json").read_text())["signed"]["expires_unix"]
        self.assert_refused("Active targets metadata is expired", now=targets_expiry)

    # Active-directory refusals ---------------------------------------------
    def test_trusted_production_root_is_required_even_for_valid_signatures(self):
        different_pin = self.work / "alternate.json"
        different_pin.write_bytes((SIGNED / "root.json").read_bytes() + b"\n")
        with mock.patch.object(CATALOG, "PRODUCTION_ROOT", different_pin):
            self.assert_refused("pinned production root")

    def test_active_metadata_tampering(self):
        def newline(role):
            return lambda d: (d / (role + ".json")).write_bytes(
                (d / (role + ".json")).read_bytes() + b"\n")

        def reformat(role):
            return lambda d: (d / (role + ".json")).write_text(
                json.dumps(json.loads((d / (role + ".json")).read_text()), indent=4))

        def resign_field(role, field, value):
            def mutate(d):
                data = json.loads((d / (role + ".json")).read_text())
                data["signed"][field] = value
                (d / (role + ".json")).write_bytes(CATALOG.encoded(data))
            return mutate

        def remove(role):
            return lambda d: (d / (role + ".json")).unlink()

        for label, mutate, pattern, exception in (
            ("targets newline", newline("targets"), "targets.json reference", SystemExit),
            ("snapshot newline", newline("snapshot"), "snapshot.json reference", SystemExit),
            ("root newline", newline("root"), "root.json is not in the builder's exact encoding",
             SystemExit),
            ("root reformatted", reformat("root"), "root.json is not in the builder's exact",
             SystemExit),
            ("targets field without signature", resign_field("targets", "expires_unix", 1),
             "targets signature threshold was not met", SystemExit),
            ("snapshot bool version", resign_field("snapshot", "version", True),
             "snapshot signature threshold|active snapshot version", SystemExit),
            ("timestamp wrong type", resign_field("timestamp", "_type", "snapshot"),
             "Invalid runtime catalog timestamp payload", SystemExit),
            ("missing timestamp", remove("timestamp"), "timestamp.json", FileNotFoundError),
        ):
            with self.subTest(label):
                self.assert_refused(pattern, active=self.active_copy(mutate),
                                    exception=exception)

    def test_active_timestamp_must_link_to_active_snapshot(self):
        def swap_snapshot_bytes(d):
            # Same signed snapshot, different bytes: timestamp link must fail.
            data = json.loads((d / "snapshot.json").read_text())
            (d / "snapshot.json").write_text(json.dumps(data, sort_keys=True) + "\n")
        self.assert_refused("snapshot.json reference does not match",
                            active=self.active_copy(swap_snapshot_bytes))


if __name__ == "__main__":
    unittest.main()
