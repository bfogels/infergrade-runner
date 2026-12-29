"""Require a new review if the desktop's transitive D-Bus baseline changes."""
import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import sys
import unittest
from pathlib import Path


@unittest.skipUnless(sys.version_info >= (3, 11), "CI uses stdlib tomllib")
class DesktopDBusTests(unittest.TestCase):
    def test_review_zbus_5_maintenance_exceptions_on_dependency_changes(self):
        import tomllib

        root = Path(__file__).resolve().parents[3]
        exemptions = tomllib.loads((root / "deny.toml").read_text())["advisories"]["ignore"]
        ids = {"RUSTSEC-2026-0370", "RUSTSEC-2026-0371", "RUSTSEC-2026-0372", "RUSTSEC-2026-0724"}
        if not any(item["id"] in ids for item in exemptions):
            return
        packages = tomllib.loads((root / "Cargo.lock").read_text())["package"]
        reviewed = {
            ("notify-rust", "4.19.0"), ("tauri-plugin-single-instance", "2.5.5"),
            ("zbus", "6.9.0"), ("zbus_macros", "6.9.0"),
            ("zbus", "5.19.0"), ("zbus_macros", "5.19.0"), ("zbus_names", "4.3.4"),
            ("zvariant", "5.15.0"), ("zvariant_derive", "5.15.0"),
        }
        tracked = {"zbus", "zbus_names", "zvariant", "zvariant_derive", "zbus_macros"}
        actual = {
            (pkg["name"], pkg["version"]) for pkg in packages
            if pkg["name"] in tracked or any(
                dep.split()[0] in tracked for dep in pkg.get("dependencies", [])
            )
        }
        # A mixed graph must keep the remaining exception scoped to single-instance.
        consumers = {
            (pkg["name"], dep) for pkg in packages
            for dep in pkg.get("dependencies", []) if dep.split()[0] == "zbus"
        }
        self.assertEqual(consumers, {
            ("notify-rust", "zbus 6.9.0"),
            ("tauri-plugin-single-instance", "zbus 5.19.0"),
        })
        self.assertEqual(actual, reviewed, "Review the three maintenance exceptions in deny.toml")

    def test_the_denial_of_service_exception_is_for_zbus_5_under_single_instance_alone(self):
        """RUSTSEC-2026-0724 is fixed in zbus 6.9.0 and has no fix for 5.x. cargo-deny ignores an advisory by its id and not by
        version, so this holds what the exception may cover: the one zbus 5 under single-instance. It also fails once nothing
        below 6.9.0 is left, because then the exception has nothing to cover and must be removed."""
        import tomllib

        root = Path(__file__).resolve().parents[3]
        ignored = any(item["id"] == "RUSTSEC-2026-0724" for item in tomllib.loads((root / "deny.toml").read_text())["advisories"]["ignore"])
        packages = tomllib.loads((root / "Cargo.lock").read_text())["package"]
        affected = sorted(pkg["version"] for pkg in packages if pkg["name"] == "zbus" and tuple(map(int, pkg["version"].split(".")[:2])) < (6, 9))
        self.assertEqual(ignored, bool(affected), "the exception for RUSTSEC-2026-0724 stands exactly while an affected zbus is locked")
        if not affected:
            return
        self.assertEqual({version.split(".")[0] for version in affected}, {"5"}, "an affected zbus 6 has a patched release: update it")
        users = {pkg["name"] for pkg in packages for dep in pkg.get("dependencies", [])
                 if dep.split()[0] == "zbus" and (len(dep.split()) < 2 or dep.split()[1] in affected)}
        self.assertEqual(users, {"tauri-plugin-single-instance"})
