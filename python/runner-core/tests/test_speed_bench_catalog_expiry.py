"""Catalog expiry disclosure for `infergrade bench` (synthetic cache only, nothing executed)."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from infergrade import speed_bench as sb  # noqa: E402
from infergrade import speed_bench_runtime as sbr  # noqa: E402
from test_speed_bench import default_runner, fake_runtime, run_with, smoke_options, write_synthetic_gguf  # noqa: E402
from test_speed_bench_runtime import FakeRuntimeCache  # noqa: E402

NOW = 1797196500  # 2026-12-13T21:15:00Z
DAY = 86400
FRESH = {"root": NOW + 3000 * DAY, "timestamp": NOW + 20 * DAY, "snapshot": NOW + 60 * DAY,
         "targets": NOW + 300 * DAY}


def role_bytes(role, version, expires, extra=None):
    signed = {"_type": role, "spec_version": "infergrade_runtime_catalog_v1", "version": version,
              "expires_unix": expires}
    signed.update(extra or {})
    return (json.dumps({"signed": signed, "signatures": [{"keyid": role, "sig_hex": "00"}]},
                       indent=2, sort_keys=True) + "\n").encode()


class CatalogExpiryTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="ig-bench-expiry-")
        self.addCleanup(shutil.rmtree, self.tempdir)
        env = mock.patch.dict(os.environ, {"INFERGRADE_RUNTIME_CACHE_DIR": self.tempdir})
        env.start()
        self.addCleanup(env.stop)
        clock = mock.patch.object(sbr.time, "time", return_value=float(NOW))
        clock.start()
        self.addCleanup(clock.stop)
        self.cache = FakeRuntimeCache(self.tempdir)
        self.pinned, _, _ = self.cache.add_build("b20000")
        self.rollback, _, _ = self.cache.add_build("b19000")
        rollback_history = self.cache.llama / "selection-history" / (self.rollback + ".json")
        record = json.loads(rollback_history.read_text())
        record["source"] = "managed_download"
        rollback_history.write_text(json.dumps(record))
        self.target_name = "infergrade/llama-cpp/b20000/test.tar.gz"

    def write(self, expiries=None, pointer="metadata", pin=None, mutate=None, timestamp_version=9):
        """Write a generation with all four role files and an active.json pointer.

        pointer: "metadata" (per-role metadata_sha256), "legacy" (no metadata, matching generation
        name), "legacy_mismatch" (no metadata, wrong name) or "malformed" (metadata not an object).
        """
        expiries = dict(FRESH, **(expiries or {}))
        pin = pin or self.pinned
        targets = {self.target_name: self.cache.target(pin, "b20000", rollback=self.rollback)}
        files = {
            "root": role_bytes("root", 1, expiries["root"]),
            "timestamp": role_bytes("timestamp", timestamp_version, expiries["timestamp"]),
            "snapshot": role_bytes("snapshot", 9, expiries["snapshot"]),
            "targets": role_bytes("targets", 8, expiries["targets"], {"targets": targets}),
        }
        digest = hashlib.sha256(b"".join(files[r] for r in ("root", "timestamp", "snapshot", "targets"))).hexdigest()
        name = "%s-%s" % (timestamp_version if type(timestamp_version) is int else 9, digest[:16])
        if pointer == "legacy_mismatch":
            name = "9-" + "0" * 16
        catalog = self.cache.llama / "catalog"
        shutil.rmtree(catalog, ignore_errors=True)
        generation = catalog / "generations" / name
        generation.mkdir(parents=True)
        for role, data in files.items():
            (generation / (role + ".json")).write_bytes(data)
        active = {"generation": name, "versions": {"root": 1, "timestamp": 9, "snapshot": 9, "targets": 8},
                  "targets_sha256": hashlib.sha256(files["targets"]).hexdigest()}
        if pointer == "metadata":
            active["metadata_sha256"] = {r: hashlib.sha256(b).hexdigest() for r, b in files.items()}
        elif pointer == "malformed":
            active["metadata_sha256"] = ["not", "an", "object"]
        if mutate:
            mutate(generation, active)
        (catalog / "active.json").write_text(json.dumps(active, indent=2))
        return generation

    def expiry(self):
        return sbr.read_active_catalog(self.cache.llama)["expiry"]

    def missing_pin_message(self):
        try:
            sbr.resolve_managed_bench_binary(root=self.cache.llama)
        except sbr.PinnedRuntimeError as error:
            self.assertEqual(error.kind, "build_missing")
            return "\n".join(sbr.recovery_guidance(error))
        self.fail("expected a missing pin")

    # States -----------------------------------------------------------------
    def test_states_for_bound_metadata(self):
        cases = {
            "all fresh": ({}, "not_expired", []),
            "timestamp expired": ({"timestamp": NOW - DAY}, "expired", []),
            "snapshot expires exactly now": ({"snapshot": NOW}, "expired", []),
            "root expired": ({"root": NOW - 1}, "expired", []),
        }
        for label, (changes, state, unbound) in cases.items():
            with self.subTest(label):
                self.write(changes)
                expiry = self.expiry()
                self.assertEqual((expiry["state"], expiry["unbound_roles"]), (state, unbound))
                self.assertEqual(expiry["earliest_expires_unix"], min(dict(FRESH, **changes).values()))
                self.assertEqual(expiry["basis"], sbr.EXPIRY_BASIS)

    def test_legacy_pointer_binds_by_generation_name_only(self):
        self.write({"timestamp": NOW - DAY}, pointer="legacy")
        self.assertEqual(self.expiry()["state"], "expired")
        self.write(pointer="legacy")
        self.assertEqual(self.expiry()["state"], "not_expired")
        self.write({"timestamp": NOW - DAY}, pointer="legacy_mismatch")
        expiry = self.expiry()
        self.assertEqual((expiry["state"], expiry["unbound_roles"]), ("unknown", ["root", "snapshot", "timestamp"]))
        self.write({"timestamp": NOW - DAY}, pointer="malformed")
        self.assertEqual(self.expiry()["state"], "unknown")

    def test_unbound_missing_or_malformed_roles_are_unknown(self):
        def tamper(role):
            return lambda g, a: (g / (role + ".json")).write_bytes((g / (role + ".json")).read_bytes() + b" ")

        def remove(role):
            return lambda g, a: (g / (role + ".json")).unlink()

        def oversized(g, a):
            (g / "snapshot.json").write_bytes(b" " * (512 * 1024 + 1))

        def legacy_missing(g, a):
            (g / "root.json").unlink()

        cases = {
            "timestamp altered": (dict(mutate=tamper("timestamp")), ["timestamp"]),
            "snapshot missing": (dict(mutate=remove("snapshot")), ["snapshot"]),
            "snapshot oversized": (dict(mutate=oversized), ["snapshot"]),
            "legacy with a missing role": (dict(pointer="legacy", mutate=legacy_missing),
                                           ["root", "snapshot", "timestamp"]),
        }
        for label, (kwargs, unbound) in cases.items():
            with self.subTest(label):
                self.write(**kwargs)
                expiry = self.expiry()
                self.assertEqual((expiry["state"], expiry["unbound_roles"]), ("unknown", unbound))

    def test_non_integer_expiry_values_are_unknown(self):
        for bad in (None, -5, 0, True, "1798000000", 1798000000.0, 2**64):
            with self.subTest(bad=bad):
                self.write({"timestamp": bad})
                expiry = self.expiry()
                self.assertEqual((expiry["state"], expiry["unbound_roles"]), ("unknown", ["timestamp"]))

    def test_known_expiry_takes_precedence_over_unavailable_role(self):
        self.write({"timestamp": NOW}, mutate=lambda g, _: (g / "snapshot.json").unlink())
        expiry = self.expiry()
        self.assertEqual(expiry["state"], "expired")
        self.assertEqual(expiry["unbound_roles"], ["snapshot"])

    def test_null_digest_map_is_not_a_legacy_pointer(self):
        self.write(mutate=lambda _, active: active.update(metadata_sha256=None))
        self.assertEqual(self.expiry()["state"], "unknown")

    def test_unreadable_timestamp_does_not_block_a_verified_installation(self):
        def bad_timestamp(directory, active):
            data = b"[" * 50000 + b"]" * 50000
            (directory / "timestamp.json").write_bytes(data)
            if "metadata_sha256" in active:
                active["metadata_sha256"]["timestamp"] = hashlib.sha256(data).hexdigest()

        for pointer in ("metadata", "legacy"):
            with self.subTest(pointer):
                self.write(pointer=pointer, mutate=bad_timestamp)
                self.assertEqual(self.expiry()["state"], "unknown")
                sbr.resolve_managed_bench_binary(root=self.cache.llama)

    def test_targets_digest_stays_mandatory(self):
        self.write(mutate=lambda g, a: a.update(targets_sha256="0" * 64))
        with self.assertRaises(sbr.PinnedRuntimeError) as caught:
            sbr.read_active_catalog(self.cache.llama)
        self.assertEqual(caught.exception.kind, "catalog_invalid")

    # Installed build stays usable ------------------------------------------
    def test_installed_pin_resolves_in_every_state_with_additive_identity(self):
        for label, kwargs, state in (
            ("fresh", {}, "not_expired"),
            ("expired", {"expiries": {"timestamp": NOW - DAY}}, "expired"),
            ("unknown", {"pointer": "legacy_mismatch"}, "unknown"),
        ):
            with self.subTest(label):
                self.write(**kwargs)
                resolved = sbr.resolve_managed_bench_binary(root=self.cache.llama)
                identity = resolved["identity"]
                self.assertEqual((identity["selection_basis"], identity["pinned"]), ("active_signed_catalog", True))
                self.assertEqual(identity["catalog"]["expiry"]["state"], state)
                self.assertNotIn(self.tempdir, json.dumps(identity["catalog"]))
                warning = sb.catalog_expiry_warning(identity)
                self.assertEqual(warning is None, state == "not_expired")

    # Guidance when the pin is missing -----------------------------------------
    def test_missing_pin_guidance_per_state(self):
        missing = "d" * 64
        self.write({"timestamp": NOW - DAY}, pin=missing)
        expired = self.missing_pin_message()
        self.assertIn("expired on 2026-12-12 21:15 UTC", expired)
        self.assertIn("renewed catalog", expired)
        self.assertIn("catalog-refresh", expired)
        for text in ("catalog-use", "Install selected build", "runtime install"):
            self.assertNotIn(text, expired)

        self.write(pin=missing)
        fresh = self.missing_pin_message()
        self.assertIn("catalog-use --target %s --consent-build %s" % (self.target_name, missing), fresh)
        self.assertIn("Install selected build", fresh)
        self.assertNotIn("expired", fresh)
        self.assertNotIn("could not confirm the staged catalog's expiry", fresh)

        self.write(pin=missing, pointer="legacy_mismatch")
        unknown = self.missing_pin_message()
        self.assertIn("could not confirm the staged catalog's expiry", unknown)
        self.assertIn("refuses an expired catalog", unknown)
        self.assertIn("catalog-use --target", unknown)

    def test_expired_guidance_keeps_the_installed_build_hint(self):
        missing = "d" * 64
        self.write({"timestamp": NOW - DAY}, pin=missing)
        alternative = "e" * 64
        with mock.patch.object(sbr, "_selected_alternative", return_value=alternative):
            message = self.missing_pin_message()
        self.assertIn("--runtime-build-id %s" % alternative, message)
        self.assertNotIn("catalog-use", message)

    # Human summary and record ---------------------------------------------------
    def test_summary_and_record_carry_one_disclosure_line(self):
        model = Path(self.tempdir) / "model.gguf"
        write_synthetic_gguf(model)
        for state, expected in (("expired", "expired on 2026-12-12 21:15 UTC"),
                                ("unknown", "could not establish"), ("not_expired", None)):
            with self.subTest(state):
                runtime = fake_runtime()
                runtime["identity"]["catalog"] = dict(runtime["identity"]["catalog"], expiry={
                    "state": state, "earliest_expires_unix": NOW - DAY,
                    "earliest_expires_utc": "2026-12-12 21:15 UTC", "unbound_roles": [],
                    "basis": sbr.EXPIRY_BASIS})
                record = run_with(smoke_options(model), default_runner(), runtime=runtime)
                summary = sb.render_summary(record)
                matching = [w for w in record["warnings"] if "catalog" in w and "verified the installed package" in w]
                if expected is None:
                    self.assertEqual(matching, [])
                    self.assertNotIn("New installs need a renewed catalog", summary)
                else:
                    self.assertEqual(len(matching), 1)
                    self.assertIn(expected, matching[0])
                    self.assertIn("WARNING       " + matching[0], summary)
                self.assertEqual(record["runtime"]["catalog"]["expiry"]["state"], state)

    def test_record_without_expiry_is_unchanged(self):
        model = Path(self.tempdir) / "model.gguf"
        write_synthetic_gguf(model)
        record = run_with(smoke_options(model), default_runner())
        self.assertEqual(record["warnings"], [])
        self.assertNotIn("expiry", record["runtime"]["catalog"])


if __name__ == "__main__":
    unittest.main()
