"""Served-catalog check, clean-install check and renewal staging. No network, no keys."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import http.client
import importlib.util
import io
import json
from pathlib import Path
import shutil
import os
import stat
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock
import own_python

REPO_ROOT = Path(__file__).resolve().parents[3]
SIGNED = REPO_ROOT / "runtime/catalog/signed"
WORKFLOW = REPO_ROOT / ".github/workflows/runtime-catalog-served-check.yml"


def load(name):
    spec = importlib.util.spec_from_file_location(name + "_under_test", REPO_ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SERVED = load("check_served_runtime_catalog")
INSTALL = load("smoke_runtime_catalog_install")
STAGE = load("stage_runtime_catalog_renewal")
DAY = 24 * 60 * 60
FILES = {role: (SIGNED / (role + ".json")).read_bytes() for role in SERVED.ROLES}
EXPIRES = {role: json.loads(data)["signed"]["expires_unix"] for role, data in FILES.items()}


class ServedCatalogTests(unittest.TestCase):
    def setUp(self):
        # The chain itself is covered by test_runtime_catalog_signing; these
        # cases exercise the decisions around it and need no OpenSSL.
        patcher = mock.patch.object(SERVED.CATALOG, "verify_signature", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def evaluate(self, now, files=FILES, committed=FILES):
        return SERVED.evaluate(files, committed, FILES["root"], now)

    def codes(self, report):
        return {(f["level"], f["code"]) for f in report["findings"]}

    def test_healthy_then_warning_then_critical_then_expired(self):
        first = EXPIRES["timestamp"]
        healthy = self.evaluate(first - 15 * DAY)
        self.assertEqual((healthy["status"], healthy["findings"]), ("ok", []))
        self.assertIsNone(SERVED.alert_markdown(healthy, "https://example.test/"))
        warning = self.evaluate(first - 14 * DAY)
        self.assertEqual(self.codes(warning), {("warning", "expiry_timestamp")})
        self.assertIn("Nothing is blocked yet", SERVED.alert_markdown(warning, "https://example.test/"))
        self.assertEqual(self.codes(self.evaluate(first - 7 * DAY)), {("critical", "expiry_timestamp")})
        expired = self.evaluate(first + DAY)
        self.assertEqual(expired["status"], "critical")
        self.assertIn("timestamp expired on", SERVED.alert_markdown(expired, "https://example.test/"))

    def test_changed_bytes_fail_verification_and_are_reported_as_different(self):
        files = dict(FILES, targets=FILES["targets"].replace(b'"revoked": false', b'"revoked": true ', 1) + b" ")
        report = self.evaluate(EXPIRES["timestamp"] - 20 * DAY, files=files)
        self.assertEqual(report["status"], "critical")
        self.assertEqual(self.codes(report), {("critical", "verification_failed"),
                                              ("warning", "differs_from_main_targets")})

    def test_a_different_root_is_refused_even_when_self_consistent(self):
        files = dict(FILES, root=FILES["root"] + b"\n")
        report = self.evaluate(EXPIRES["timestamp"] - 20 * DAY, files=files)
        self.assertIn(("critical", "verification_failed"), self.codes(report))

    def test_an_unpublished_renewal_is_a_warning_not_a_failure(self):
        committed = dict(FILES, timestamp=FILES["timestamp"] + b"\n")
        report = self.evaluate(EXPIRES["timestamp"] - 20 * DAY, committed=committed)
        self.assertEqual((report["status"], self.codes(report)),
                         ("warning", {("warning", "differs_from_main_timestamp")}))

    def run_main(self, output, **patches):
        with contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(SERVED.CATALOG, "openssl_binary", **patches.get("openssl", {})), \
                mock.patch.object(SERVED, "fetch_role", **patches["fetch"]):
            return SERVED.main(["--output-dir", str(output), "--now", str(patches.get("now", 0))])

    def test_main_writes_report_files_and_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "out"
            serve = {"side_effect": lambda url, role: FILES[role]}
            self.assertEqual(self.run_main(output, fetch=serve, now=EXPIRES["timestamp"] - 20 * DAY), 0)
            self.assertFalse((output / "alert.md").exists())
            self.assertEqual((output / "served/targets.json").read_bytes(), FILES["targets"])
            self.assertEqual(self.run_main(output, fetch=serve, now=EXPIRES["timestamp"] - DAY), 1)
            self.assertTrue((output / "alert.md").exists())

    def test_an_unreachable_catalog_is_critical(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            self.assertEqual(self.run_main(output, fetch={"side_effect": ValueError("could not fetch")}), 1)
            self.assertIn("could not fetch", (output / "alert.md").read_text())

    def test_text_chosen_by_the_server_never_reaches_the_alert(self):
        bait = "down @someone [renew here](https://evil.example/)"

        class Opener:
            def open(self, url, timeout):
                raise urllib.error.HTTPError(url, 503, bait, {}, None)

        with self.assertRaises(ValueError) as caught:
            SERVED.fetch_role("https://example.test/", "root", pause=0, opener=Opener())
        self.assertEqual(str(caught.exception), "could not fetch root.json (HTTP 503)")
        for marker in "@[]<>`*!#:/.":
            self.assertNotIn(marker, SERVED.plain(bait + "<b>`*!#\n"))

    def test_malformed_metadata_is_reported_not_raised(self):
        for label, data in (("not json", b"@someone"), ("deeply nested", b"[" * 200000), ("wrong shape", b"[]")):
            with self.subTest(label):
                report = self.evaluate(EXPIRES["timestamp"] - 20 * DAY, files=dict(FILES, timestamp=data))
                self.assertIn(("critical", "verification_failed"), self.codes(report))
                self.assertNotIn("someone", SERVED.alert_markdown(report, "https://example.test/"))

    def test_a_missing_local_tool_never_becomes_a_catalog_alert(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with self.assertRaises(SystemExit):
                self.run_main(output, openssl={"side_effect": SystemExit("OpenSSL 3.0 or newer is required")},
                              fetch={"side_effect": AssertionError("must not fetch")})
            self.assertEqual(list(output.iterdir()), [])

    def test_fetch_bounds_scheme_size_and_retries(self):
        with self.assertRaisesRegex(ValueError, "https"):
            SERVED.fetch_role("http://example.test/", "root")

        class Opener:
            def __init__(self, replies):
                self.replies = list(replies)

            def open(self, url, timeout):
                reply = self.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return io.BytesIO(reply)

        flaky = Opener([http.client.IncompleteRead(b""), b"{}"])
        self.assertEqual(SERVED.fetch_role("https://example.test/", "root", pause=0, opener=flaky), b"{}")
        for label, replies in (("down", [OSError("reset")] * 3), ("empty", [b""]),
                               ("oversized", [b"x" * (SERVED.SIZE_LIMITS["root"] + 1)])):
            with self.subTest(label), self.assertRaises(ValueError):
                SERVED.fetch_role("https://example.test/", "root", pause=0, opener=Opener(replies))


FAKE_CLI = '''#!%s
import json, os, sys
from pathlib import Path
args = sys.argv[2:]
cache = Path(os.environ["INFERGRADE_RUNTIME_CACHE_DIR"]) / "llama.cpp"
targets = json.loads(Path(%r).read_bytes())["signed"]["targets"]
def select(build):
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "selected_runtime.json").write_text(json.dumps({"runtime_build": {"runtime_build_id": build}}))
assert not any(k in os.environ for k in ("GITHUB_TOKEN", "HF_TOKEN"))
name, custom = next((n, t["custom"]) for n, t in sorted(targets.items()))
if args[0] == "catalog-refresh":
    if os.environ.get("FAKE_EXPIRED"):
        sys.exit("error: runtime catalog timestamp metadata is expired\\n\\nusage")
    print(json.dumps({"catalog": {"targets": targets, "versions": {"timestamp": 8}}}))
elif args[0] == "install":
    select(custom["rollback_runtime_build_id"]); print("{}")
elif args[0] == "catalog-use":
    assert args[args.index("--consent-build") + 1] == custom["runtime_build_id"]
    select(custom["runtime_build_id"]); print("{}")
elif args[0] == "rollback":
    if not os.environ.get("FAKE_STUCK"):
        select(args[-1])
    print("{}")
'''


@unittest.skipIf(sys.platform == "win32", "uses a shebang script as the CLI")
class CleanInstallTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.cli = self.work / "cli"
        self.cli.write_text(FAKE_CLI % (own_python.LINE, str(SIGNED / "targets.json")))
        self.cli.chmod(self.cli.stat().st_mode | stat.S_IXUSR)

    def smoke(self, **env):
        with mock.patch.dict("os.environ", dict(env, GITHUB_TOKEN="must-not-reach-the-cli")):
            return INSTALL.smoke(self.cli, self.work / "out", host=("macos", "aarch64"))

    def test_installs_the_exact_build_then_returns_to_the_fallback(self):
        report = self.smoke()
        self.assertEqual((report["status"], report["source"]), ("passed", "public_catalog"))
        self.assertNotEqual(report["installed_build_id"], report["rolled_back_to"])

    def test_expired_catalog_and_a_rollback_that_does_nothing_both_fail(self):
        with self.assertRaisesRegex(ValueError, "metadata is expired$"):
            self.smoke(FAKE_EXPIRED="1")
        shutil.rmtree(self.work / "out")
        with self.assertRaisesRegex(ValueError, "the rollback selected build"):
            self.smoke(FAKE_STUCK="1")

    def test_no_usable_target_is_an_error(self):
        targets = json.loads(FILES["targets"])["signed"]["targets"]
        with self.assertRaisesRegex(ValueError, "no usable"):
            INSTALL.pick_target(targets, "linux", "x86_64")
        for target in targets.values():
            target["custom"]["revoked"] = True
        with self.assertRaisesRegex(ValueError, "no usable"):
            INSTALL.pick_target(targets, "macos", "aarch64")


class StageRenewalTests(unittest.TestCase):
    NOW = 1797698000

    def source(self, **versions):
        source = json.loads((REPO_ROOT / "runtime/catalog/catalog-source.json").read_text())
        source["versions"].update(versions)
        return source

    def test_skips_the_burned_timestamp_and_keeps_targets(self):
        source = self.source(snapshot=8, timestamp=8)
        staged = STAGE.staged_source(source, {"snapshot": 8, "timestamp": 8}, self.NOW)
        self.assertEqual((staged["versions"]["snapshot"], staged["versions"]["timestamp"]), (9, 10))
        self.assertEqual(staged["activation_status"], "staged_candidate")
        self.assertEqual(staged["targets"], source["targets"])
        self.assertLessEqual(staged["expires_unix"]["timestamp"], staged["expires_unix"]["snapshot"])
        self.assertLessEqual(staged["expires_unix"]["snapshot"], source["expires_unix"]["targets"])

    def test_restaging_never_reuses_a_version_that_was_already_staged(self):
        staged = STAGE.staged_source(self.source(snapshot=9, timestamp=10),
                                     {"snapshot": 9, "timestamp": 10}, self.NOW)
        self.assertEqual((staged["versions"]["snapshot"], staged["versions"]["timestamp"]), (10, 11))

    def test_versions_from_a_reverted_stage_stay_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            path = repo / "runtime/catalog/catalog-source.json"
            path.parent.mkdir(parents=True)
            git = ["git", "-C", temporary, "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
            subprocess.run(git + ["init", "-q"], check=True)
            for snapshot, timestamp in ((8, 8), (9, 10), (8, 8)):
                path.write_text(json.dumps(self.source(snapshot=snapshot, timestamp=timestamp)))
                subprocess.run(git + ["add", "-A"], check=True)
                subprocess.run(git + ["commit", "-qm", "x"], check=True)
            highest = STAGE.highest_versions(repo, self.source(snapshot=8, timestamp=8),
                                             {"snapshot": 8, "timestamp": 8})
            self.assertEqual(highest, {"snapshot": 9, "timestamp": 10})

    def test_a_refused_stage_restores_the_source_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            repo = Path(temporary)
            shutil.copytree(REPO_ROOT / "runtime/catalog", repo / "runtime/catalog")
            path = repo / "runtime/catalog/catalog-source.json"
            before = path.read_bytes()
            with mock.patch.object(STAGE.CATALOG, "preflight_renewal", side_effect=SystemExit("refused")), \
                    self.assertRaises(SystemExit):
                STAGE.main(["--repo", str(repo)])
            self.assertEqual(path.read_bytes(), before)


FAKE_GH = """#!/bin/bash
echo "$@" >> "$GH_LOG"
case "$1 $2" in
  "issue list") echo "$FAKE_NUMBER" ;;
  "issue view") echo "$FAKE_BODY" ;;
esac
"""


@unittest.skipIf(sys.platform == "win32" or not shutil.which("jq") or not shutil.which("bash"), "needs bash and jq")
class TrackingIssueTests(unittest.TestCase):
    """Runs the workflow's real shell step against a stand-in for gh."""

    def track(self, served="success", install="success", status=None, number="5", body=""):
        script = WORKFLOW.read_text(encoding="utf-8").rsplit("        run: |\n", 1)[1]
        script = "\n".join(line[10:] for line in script.splitlines())
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            (work / "gh").write_text(FAKE_GH)
            (work / "gh").chmod(0o755)
            if status:
                (work / "served-check").mkdir()
                (work / "served-check/report.json").write_text(json.dumps({"status": status}))
                if status != "ok":
                    (work / "served-check/alert.md").write_text("alert\n")
            env = dict(os.environ, PATH="%s:%s" % (work, os.environ["PATH"]), GH_LOG=str(work / "log"), TITLE="t",
                       SERVED=served, INSTALL=install, RUN_URL="https://example.test/run", FAKE_NUMBER=number, FAKE_BODY=body)
            subprocess.run(["bash", "-c", script], cwd=temporary, env=env, check=True, capture_output=True)
            return [" ".join(line.split()[:2]) for line in (work / "log").read_text().splitlines() if line.startswith("issue ")]

    def test_closes_only_on_positive_evidence(self):
        self.assertEqual(self.track(status="ok"), ["issue list", "issue close"])
        self.assertEqual(self.track(status="ok", number=""), ["issue list"])
        self.assertNotIn("issue close", self.track(status=None))
        self.assertNotIn("issue close", self.track(status="warning"))
        self.assertNotIn("issue close", self.track(status="ok", install="failure"))

    def test_opens_then_comments_once_when_it_gets_worse(self):
        self.assertEqual(self.track(status="warning", number=""), ["issue list", "issue create"])
        self.assertNotIn("issue comment", self.track(status="warning"))
        worse = dict(status="critical", served="failure")
        self.assertEqual(self.track(body="<!-- state: warning -->", **worse),
                         ["issue list", "issue view", "issue comment", "issue edit"])
        self.assertNotIn("issue comment", self.track(body="<!-- state: blocked -->", **worse))


class ServedWorkflowTests(unittest.TestCase):
    def test_only_the_tracking_job_can_write_and_it_runs_no_repository_code(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        checks, track = text.split("\n  track:", 1)
        self.assertIn("\npermissions: {}\n", checks)
        self.assertNotIn("issues: write", checks)
        self.assertEqual(track.count("issues: write"), 1)
        self.assertNotIn("actions/checkout", track)
        self.assertNotIn("scripts/", track)
        self.assertIn("if: always() && github.ref == 'refs/heads/main'", track)
        self.assertEqual(checks.count("if: github.ref == 'refs/heads/main'"), 2)
        self.assertEqual(checks.count("persist-credentials: false"), 2)
        for marker in ("secrets.", "environment:", "_PRIVATE_KEY", "contents: write", "pull_request"):
            self.assertNotIn(marker, text)


if __name__ == "__main__":
    unittest.main()
