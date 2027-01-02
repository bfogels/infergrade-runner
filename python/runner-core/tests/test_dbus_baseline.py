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
        ids = {"RUSTSEC-2026-0370", "RUSTSEC-2026-0371", "RUSTSEC-2026-0372"}
        if not any(item["id"] in ids for item in exemptions):
            return
        packages = tomllib.loads((root / "Cargo.lock").read_text())["package"]
        reviewed = {
            ("notify-rust", "4.19.0"), ("tauri-plugin-single-instance", "2.5.5"),
            ("zbus", "6.12.0"), ("zbus_macros", "6.12.0"),
            ("zbus", "5.19.3"), ("zbus_macros", "5.19.3"), ("zbus_names", "4.3.4"),
            ("zvariant", "5.15.2"), ("zvariant_derive", "5.15.0"),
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
            ("notify-rust", "zbus 6.12.0"),
            ("tauri-plugin-single-instance", "zbus 5.19.3"),
        })
        self.assertEqual(actual, reviewed, "Review the three maintenance exceptions in deny.toml")
