import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts/build_runtime_catalog.py"
SPEC = importlib.util.spec_from_file_location("build_runtime_catalog", SCRIPT_PATH)
CATALOG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CATALOG)

FIXED_NOW = 1890000000  # before the fixture's hard-coded 1900000000 expiries
FIXED_TIMESTAMP_EXPIRES = FIXED_NOW + 21 * 24 * 60 * 60


class RuntimeCatalogSigningTests(unittest.TestCase):
    def setUp(self):
        clock = mock.patch.object(CATALOG.time, "time", return_value=float(FIXED_NOW))
        clock.start()
        self.addCleanup(clock.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.private = self.root / "private"
        self.public = self.root / "public"
        self.source = self.root / "source.json"
        self.source.write_text(
            json.dumps(
                {
                    "versions": {"root": 1, "timestamp": 1, "snapshot": 1, "targets": 1},
                    "expires_unix": {
                        "root": 2000000000,
                        "timestamp": FIXED_TIMESTAMP_EXPIRES,
                        "snapshot": 1900000000,
                        "targets": 1900000000,
                    },
                    "signing_environment": "production",
                    "publisher_policies": {
                        "infergrade": {
                            "target_prefix": "infergrade/",
                            "allowed_origins": ["upstream_official"],
                        }
                    },
                    "targets": {},
                }
            ),
            encoding="utf-8",
        )
        for name in CATALOG.KEY_NAMES:
            CATALOG.create_key(
                name,
                self.private / (name + ".pem"),
                self.public / (name + ".json"),
            )

    def tearDown(self):
        self.temporary.cleanup()

    def prepare_payload(self):
        payload = self.root / "root-payload.json"
        CATALOG.prepare_root(
            self.source,
            [self.public / (name + ".json") for name in CATALOG.KEY_NAMES],
            payload,
        )
        return payload

    def assemble_root(self):
        payload = self.prepare_payload()
        signatures = []
        for name in ("root-1", "root-2"):
            signature = self.root / (name + ".signature.json")
            CATALOG.sign_root(payload, name, self.private / (name + ".pem"), signature)
            signatures.append(signature)
        assembled = self.root / "root.json"
        CATALOG.assemble_root(payload, signatures, assembled)
        return assembled

    def test_detached_root_signatures_assemble_and_online_build_needs_no_root_keys(self):
        assembled = self.assemble_root()

        for name in CATALOG.ROOT_KEY_NAMES:
            (self.private / (name + ".pem")).unlink()
        output = self.root / "signed"
        projection = self.root / "projection.json"
        CATALOG.build_online(self.source, assembled, self.private, output, projection)

        self.assertEqual(
            json.loads((output / "root.json").read_text()),
            json.loads(assembled.read_text()),
        )
        self.assertEqual(
            json.loads(projection.read_text())["signing_environment"],
            "production",
        )

    def test_split_online_roles_assemble_and_timestamp_refresh_needs_one_key(self):
        assembled = self.assemble_root()
        partial = self.root / "partial"
        CATALOG.build_targets_snapshot(
            self.source,
            assembled,
            self.private / "targets.pem",
            self.private / "snapshot.pem",
            partial,
        )
        first_timestamp = partial / "timestamp.json"
        CATALOG.build_timestamp(
            self.source,
            assembled,
            partial / "snapshot.json",
            self.private / "timestamp.pem",
            first_timestamp,
        )
        complete = self.root / "complete"
        CATALOG.assemble_generation(
            partial / "root.json",
            first_timestamp,
            partial / "snapshot.json",
            partial / "targets.json",
            complete,
            self.root / "projection.json",
        )

        for name in CATALOG.ROOT_KEY_NAMES + ("snapshot", "targets"):
            (self.private / (name + ".pem")).unlink()
        refreshed = self.root / "timestamp-refreshed.json"
        CATALOG.refresh_timestamp(
            complete / "root.json",
            complete / "snapshot.json",
            complete / "timestamp.json",
            self.private / "timestamp.pem",
            FIXED_TIMESTAMP_EXPIRES,
            refreshed,
        )
        self.assertEqual(
            json.loads(refreshed.read_text())["signed"]["version"],
            json.loads(first_timestamp.read_text())["signed"]["version"] + 1,
        )
        refreshed_generation = self.root / "refreshed"
        CATALOG.assemble_generation(
            complete / "root.json",
            refreshed,
            complete / "snapshot.json",
            complete / "targets.json",
            refreshed_generation,
            previous_dir=complete,
        )

    def test_generation_rejects_same_version_content_change_and_wrong_timestamp_key(self):
        assembled = self.assemble_root()
        output = self.root / "signed"
        CATALOG.build_online(self.source, assembled, self.private, output)
        altered_source = json.loads(self.source.read_text())
        altered_source["signing_environment"] = "altered"
        altered_source_path = self.root / "altered-source.json"
        altered_source_path.write_text(json.dumps(altered_source))
        altered = self.root / "altered"
        CATALOG.build_online(altered_source_path, assembled, self.private, altered)
        with self.assertRaisesRegex(SystemExit, "without a version bump"):
            CATALOG.assemble_generation(
                altered / "root.json",
                altered / "timestamp.json",
                altered / "snapshot.json",
                altered / "targets.json",
                self.root / "bad-generation",
                previous_dir=output,
            )

        with self.assertRaisesRegex(SystemExit, "does not match root role"):
            CATALOG.refresh_timestamp(
                output / "root.json",
                output / "snapshot.json",
                output / "timestamp.json",
                self.private / "targets.pem",
                FIXED_TIMESTAMP_EXPIRES,
                self.root / "wrong-key-timestamp.json",
            )

        reformatted = self.root / "reformatted-targets.json"
        reformatted.write_text(json.dumps(json.loads((output / "targets.json").read_text())))
        with self.assertRaisesRegex(SystemExit, "targets.json reference"):
            CATALOG.assemble_generation(
                output / "root.json",
                output / "timestamp.json",
                output / "snapshot.json",
                reformatted,
                self.root / "reformatted-generation",
            )

    def test_assemble_rejects_signature_for_a_changed_payload(self):
        payload = self.prepare_payload()
        signatures = []
        for name in ("root-1", "root-2"):
            signature = self.root / (name + ".signature.json")
            CATALOG.sign_root(payload, name, self.private / (name + ".pem"), signature)
            signatures.append(signature)
        changed = json.loads(payload.read_text())
        changed["version"] = 2
        payload.write_text(json.dumps(changed), encoding="utf-8")

        with self.assertRaisesRegex(SystemExit, "does not match"):
            CATALOG.assemble_root(payload, signatures, self.root / "root.json")

    def test_sign_root_rejects_the_wrong_custodian_key(self):
        payload = self.prepare_payload()
        with self.assertRaisesRegex(SystemExit, "does not match"):
            CATALOG.sign_root(
                payload,
                "root-1",
                self.private / "root-2.pem",
                self.root / "bad-signature.json",
            )

    def test_root_policy_rejects_reused_keys_and_online_role_remapping(self):
        duplicate = json.loads((self.public / "root-2.json").read_text())
        duplicate["keyid"] = "root-3"
        (self.public / "root-3.json").write_text(json.dumps(duplicate))
        with self.assertRaisesRegex(SystemExit, "distinct public keys"):
            self.prepare_payload()

        CATALOG.create_key(
            "root-3",
            self.root / "replacement-private" / "root-3.pem",
            self.root / "replacement-public" / "root-3.json",
        )
        payload = self.root / "root-payload.json"
        descriptors = [
            self.root / "replacement-public" / "root-3.json"
            if name == "root-3"
            else self.public / (name + ".json")
            for name in CATALOG.KEY_NAMES
        ]
        CATALOG.prepare_root(self.source, descriptors, payload)
        signed = json.loads(payload.read_text())
        signed["roles"]["targets"] = {"keyids": ["timestamp"], "threshold": 1}
        with self.assertRaisesRegex(SystemExit, "exact configured role policy"):
            CATALOG.verify_root({"signed": signed, "signatures": []})

    def test_active_production_generation_matches_the_staged_root_and_source(self):
        production_root = json.loads(
            (REPO_ROOT / "runtime/catalog/roots/production-v1.json").read_text()
        )
        active_root = json.loads(
            (REPO_ROOT / "runtime/catalog/signed/root.json").read_text()
        )

        CATALOG.verify_root(production_root)
        self.assertEqual(production_root["signed"]["roles"]["root"]["threshold"], 2)
        self.assertEqual(len(production_root["signed"]["roles"]["root"]["keyids"]), 3)
        self.assertEqual(production_root, active_root)
        source = json.loads(
            (REPO_ROOT / "runtime/catalog/catalog-source.json").read_text()
        )
        active_targets = json.loads(
            (REPO_ROOT / "runtime/catalog/signed/targets.json").read_text()
        )
        active_snapshot = json.loads(
            (REPO_ROOT / "runtime/catalog/signed/snapshot.json").read_text()
        )
        active_timestamp = json.loads(
            (REPO_ROOT / "runtime/catalog/signed/timestamp.json").read_text()
        )
        self.assertEqual(source["signing_environment"], "production")
        self.assertEqual(active_targets["signed"]["signing_environment"], "production")
        active_versions = {
            "root": active_root["signed"]["version"],
            "timestamp": active_timestamp["signed"]["version"],
            "snapshot": active_snapshot["signed"]["version"],
            "targets": active_targets["signed"]["version"],
        }
        directory = REPO_ROOT / "runtime/catalog/signed"
        if source.get("activation_status") == "staged_candidate":
            # Exercise the dispatch gate deterministically. Dispatch itself uses the real clock.
            CATALOG.preflight_renewal(
                directory.parent / "catalog-source.json", directory,
                source["expires_unix"]["timestamp"] - CATALOG.TIMESTAMP_MAX_LIFETIME_SECONDS,
            )
        else:
            self.assertEqual(source.get("activation_status"), "active")
            self.assertEqual(source["versions"], active_versions)
            self.assertEqual(source["expires_unix"]["root"], active_root["signed"]["expires_unix"])
            self.assertEqual(source["publisher_policies"], active_root["signed"]["publisher_policies"])
            targets = CATALOG.staged_targets_signed(source)
            snapshot = CATALOG.staged_snapshot_signed(source, (directory / "targets.json").read_bytes())
            self.assertEqual(CATALOG.canonical_bytes(targets), CATALOG.canonical_bytes(active_targets["signed"]))
            self.assertEqual(CATALOG.canonical_bytes(snapshot), CATALOG.canonical_bytes(active_snapshot["signed"]))
            # Assembly below independently verifies the timestamp's signed snapshot link.
            self.assertEqual(source["expires_unix"]["timestamp"], active_timestamp["signed"]["expires_unix"])
        with tempfile.TemporaryDirectory() as temporary:
            CATALOG.assemble_generation(
                REPO_ROOT / "runtime/catalog/signed/root.json",
                REPO_ROOT / "runtime/catalog/signed/timestamp.json",
                REPO_ROOT / "runtime/catalog/signed/snapshot.json",
                REPO_ROOT / "runtime/catalog/signed/targets.json",
                Path(temporary) / "verified",
                Path(temporary) / "runtime_trust_catalog.json",
            )

    def test_openssl_preflight_rejects_old_or_missing_binary_with_actionable_message(self):
        CATALOG._validated_openssl_binary.cache_clear()
        with mock.patch.dict(os.environ, {"OPENSSL_BIN": "missing-openssl"}, clear=False):
            with mock.patch.object(CATALOG.shutil, "which", return_value=None):
                with self.assertRaisesRegex(SystemExit, "set OPENSSL_BIN"):
                    CATALOG.openssl_binary()

        CATALOG._validated_openssl_binary.cache_clear()
        completed = CATALOG.subprocess.CompletedProcess(
            ["/usr/bin/openssl", "version"],
            0,
            stdout=b"OpenSSL 1.1.1u  30 May 2023\n",
            stderr=b"",
        )
        with mock.patch.dict(os.environ, {"OPENSSL_BIN": "/usr/bin/openssl"}, clear=False):
            with mock.patch.object(CATALOG.shutil, "which", return_value="/usr/bin/openssl"):
                with mock.patch.object(CATALOG.subprocess, "run", return_value=completed):
                    with self.assertRaisesRegex(SystemExit, "OpenSSL 3.0 or newer"):
                        CATALOG.openssl_binary()

    def test_openssl_search_skips_old_copies_and_honors_an_explicit_choice(self):
        folders = ("old", "libre", "new")
        old, libre, new = (os.path.join(folder, "openssl") for folder in folders)
        brew, chosen = "brew-openssl", "chosen-openssl"
        versions = {
            old: b"OpenSSL 1.1.1u  30 May 2023\n",
            libre: b"LibreSSL 3.3.6\n",
            new: b"OpenSSL 3.6.3 9 Jun 2026\n",
            brew: b"OpenSSL 3.5.0 8 Apr 2025\n",
            chosen: b"OpenSSL 3.0.2 15 Mar 2022\n",
        }

        def find(configured, path_folders, installed):
            """Search with only the installed copies present; also return which ones were asked."""
            asked = []

            def version(command, **_kwargs):
                asked.append(command[0])
                return CATALOG.subprocess.CompletedProcess(command, 0, stdout=versions[command[0]], stderr=b"")

            with mock.patch.object(CATALOG, "OPENSSL_USUAL_PLACES", (brew,)), \
                    mock.patch.object(CATALOG.shutil, "which",
                                      side_effect=lambda name, path=None: name if name in installed else None), \
                    mock.patch.object(CATALOG.subprocess, "run", side_effect=version):
                try:
                    found = CATALOG._validated_openssl_binary.__wrapped__(configured, os.pathsep.join(path_folders))
                except SystemExit as error:
                    found = error
            return found, asked

        everything = set(versions)
        with self.subTest("OPENSSL_BIN is good"):
            self.assertEqual(find(chosen, folders, everything), (chosen, [chosen]))
        with self.subTest("OPENSSL_BIN is too old, with no fallback"):
            error, asked = find(old, folders, everything)
            self.assertRegex(str(error), "1.1.1u.*set OPENSSL_BIN")
            self.assertEqual(asked, [old])
        with self.subTest("an old copy comes first on PATH"):
            self.assertEqual(find("", folders, everything), (new, [old, libre, new]))
        with self.subTest("none on PATH, one from Homebrew"):
            self.assertEqual(find("", folders, {brew}), (brew, [brew]))
        with self.subTest("only copies that are too old"):
            error, _asked = find("", folders, {old, libre})
            self.assertRegex(str(error), "1.1.1u.*LibreSSL 3.3.6.*brew install openssl@3.*apt install openssl")
        with self.subTest("none anywhere"):
            error, _asked = find("", folders, set())
            self.assertRegex(str(error), "'openssl' was not found.*brew install openssl@3")

    def test_openssl_failure_surfaces_stderr(self):
        failure = CATALOG.subprocess.CalledProcessError(
            1,
            ["openssl", "pkeyutl"],
            stderr=b"operation not supported for this keytype",
        )
        with mock.patch.object(CATALOG, "openssl_binary", return_value="/usr/bin/openssl"):
            with mock.patch.object(CATALOG.subprocess, "run", side_effect=failure):
                with self.assertRaisesRegex(SystemExit, "operation not supported"):
                    CATALOG.run_openssl(["pkeyutl"], operation="testing signing")


if __name__ == "__main__":
    unittest.main()
