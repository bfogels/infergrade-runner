"""version selection and fail-closed rejection in the calibration CLI (real subprocesses, synthetic files)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, "python/runner-core/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_capability_calibration_sources as base  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "scripts" / "audit_capability_calibration.py"
KEY = base.KEY


class CalibrationCliTests(unittest.TestCase):
    setUp = base.CalibrationSourceTests.setUp
    bundle = base.CalibrationSourceTests.bundle
    run_dir = base.CalibrationSourceTests.run_dir
    _edit_summary = base.CalibrationSourceTests._edit_summary

    def cli(self, *args):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.work), "TMPDIR": str(self.work),
               "PYTHONPATH": str(REPO_ROOT / "python" / "runner-core" / "src")}
        done = subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)], cwd=str(REPO_ROOT),
                              env=env, capture_output=True, text=True, timeout=120)
        return done.returncode, json.loads(done.stdout), done.stderr

    def forge_invalid(self, bundle):
        path = self.run_dir(bundle) / "capability_run.json"
        payload = json.loads(path.read_text())
        payload["_source"] = "/forged"  # schema-invalid strict artifact
        path.write_text(json.dumps(payload))

    def test_two_policies_fail_clearly_and_identically_in_both_orders(self):
        v2, v3 = self.bundle("v2", policy=base.harness.V2), self.bundle("v3", policy=base.harness.V3)
        first = self.cli(v2, v3, "--benchmark-id", KEY)
        second = self.cli(v3, v2, "--benchmark-id", KEY)
        self.assertEqual(first[0], 3)
        self.assertEqual(first[:2], second[:2])
        report = first[1]
        self.assertEqual((report["error"], report["eligible_version_count"]), ("ambiguous_benchmark_versions", 2))
        self.assertEqual([v["observation_count"] for v in report["eligible_versions"]], [1, 1])
        self.assertIn("--score-version", report["guidance"])
        self.assertNotIn(str(self.work), json.dumps(report))
        for version in (v["score_version"] for v in report["eligible_versions"]):
            code, audited, _ = self.cli(v2, v3, "--score-version", version)
            self.assertEqual((code, audited["score_version"], audited["metrics"]["observation_count"]),
                             (0, version, 1))

    def test_single_admitted_version_is_selected(self):
        code, report, _ = self.cli(self.bundle("v3", policy=base.harness.V3), "--benchmark-id", KEY)
        self.assertEqual(code, 0)
        self.assertTrue(report["score_version"].endswith(base.harness.V3))
        self.assertEqual(report["metrics"]["observation_count"], 1)

    def test_invalid_strict_artifact_blocks_every_policy_version(self):
        v2, v3 = self.bundle("v2", policy=base.harness.V2), self.bundle("v3", policy=base.harness.V3)
        bad = self.bundle("bad", policy=base.harness.V3)
        self.forge_invalid(bad)
        _, v3_alone, _ = self.cli(v3, "--benchmark-id", KEY)
        for args in ((v3, bad, "--benchmark-id", KEY), (bad, v3, "--benchmark-id", KEY),
                     (v3, bad, "--score-version", v3_alone["score_version"])):
            with self.subTest(args=[str(a)[-8:] for a in args]):
                code, report, _ = self.cli(*args)
                self.assertEqual(code, 0)
                self.assertEqual(report["metrics"]["rejected_capability_run_count"], 1)
                self.assertIn("capability_run_admission_rejected", report["blockers"])
        # Cross-policy: the same invalid record also blocks the v2 version.
        _, v2_alone, _ = self.cli(v2, "--benchmark-id", KEY)
        code, report, _ = self.cli(v2, bad, "--score-version", v2_alone["score_version"])
        self.assertIn("capability_run_admission_rejected", report["blockers"])

    def test_forged_rejection_never_selects_a_version(self):
        v2 = self.bundle("v2", policy=base.harness.V2)
        bad = self.bundle("bad", policy=base.harness.V3)
        self.forge_invalid(bad)  # its claimed (v3) version must not be chosen
        for order in ((v2, bad), (bad, v2)):
            code, report, _ = self.cli(*order, "--benchmark-id", KEY)
            self.assertEqual(code, 0)
            self.assertFalse(report["score_version"].endswith(base.harness.V3))
            self.assertEqual(report["metrics"]["rejected_capability_run_count"], 1)

    def test_no_admitted_version_keeps_an_informative_result(self):
        failed = self.bundle("failed")
        self._edit_summary(failed, lambda s: s.update(status="failed"))
        bad = self.bundle("bad")
        self.forge_invalid(bad)
        code, report, _ = self.cli(failed, bad, "--benchmark-id", KEY)
        self.assertEqual(code, 0)
        self.assertEqual(report["score_version"], "benchmark:%s:unknown" % KEY)
        self.assertEqual(report["metrics"]["withheld_capability_run_count"], 1)
        self.assertEqual(report["metrics"]["rejected_capability_run_count"], 1)
        self.assertEqual(report["metrics"]["observation_count"], 0)

    def test_unknown_benchmark_id(self):
        code, report, _ = self.cli(self.bundle("v3"), "--benchmark-id", "no_such_benchmark")
        self.assertEqual(code, 0)
        self.assertEqual(report["score_version"], "benchmark:no_such_benchmark:unknown")
        self.assertEqual((report["metrics"]["observation_count"],
                          report["metrics"]["rejected_capability_run_count"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
