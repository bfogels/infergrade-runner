"""Reservation history check, exercised on throwaway local Git repositories.

No network, keys or signing. Signed files are synthetic envelopes whose
payloads are rebuilt with the builder's own staged-payload helpers.
"""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import copy
import importlib.util
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "check_catalog_reservations", REPO_ROOT / "scripts/check_catalog_reservations.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
CATALOG = CHECK.CATALOG

GEN8 = {
    "activation_status": "active",
    "versions": {"root": 1, "timestamp": 8, "snapshot": 8, "targets": 8},
    "expires_unix": {"root": 1942272000, "timestamp": 1787184000,
                     "snapshot": 1792454400, "targets": 1816041600},
    "signing_environment": "production",
    "publisher_policies": {"infergrade": {"target_prefix": "infergrade/"}},
    "targets": {"infergrade/llama-b10069": {"length": 1, "sha256": "a" * 64}},
}
ROOT = {"signed": {"_type": "root", "version": 1, "expires_unix": 1942272000},
        "signatures": []}


def staged(**changes):
    source = copy.deepcopy(GEN8)
    source["activation_status"] = "staged_candidate"
    source["versions"].update({"snapshot": 9, "timestamp": 10})
    source["expires_unix"].update({"snapshot": 1802000000, "timestamp": 1798500000})
    for dotted, value in changes.items():
        node, field = source, dotted
        if "." in dotted:
            section, field = dotted.split(".", 1)
            node = source[section]
        node[field] = value
    return source


def signed_files(source):
    """Envelopes whose payloads are exactly what the builder stages from source."""
    def env(role, payload):
        return CATALOG.encoded({"signed": payload, "signatures": [{"keyid": role, "sig_hex": "00"}]})
    targets = env("targets", CATALOG.staged_targets_signed(source))
    snapshot = env("snapshot", CATALOG.staged_snapshot_signed(source, targets))
    timestamp = env("timestamp", {
        "_type": "timestamp", "spec_version": CATALOG.SPEC_VERSION,
        "version": source["versions"]["timestamp"],
        "expires_unix": source["expires_unix"]["timestamp"],
        "meta": {"snapshot.json": CATALOG.meta_reference(source["versions"]["snapshot"], snapshot)},
    })
    return {CHECK.SIGNED % "targets": targets, CHECK.SIGNED % "snapshot": snapshot,
            CHECK.SIGNED % "timestamp": timestamp}


def imported(source):
    return {CHECK.SOURCE: {**source, "activation_status": "active"}, **signed_files(source)}


class Repo:
    def __init__(self, path):
        path.mkdir()
        self.path = path
        self.env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@invalid",
                    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@invalid"}
        self.git("init", "-q", "-b", "main")

    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.path), *args], env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, message, files):
        for rel, value in files.items():
            target = self.path / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(value, bytes):
                target.write_bytes(value)
            elif isinstance(value, dict):
                target.write_text(json.dumps(value, indent=2) + "\n")
            else:
                target.write_text(value)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")


class ReservationCheckTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.count = 0

    def repo(self, baseline_on_main=True):
        self.count += 1
        repo = Repo(self.work / ("r%d" % self.count))
        repo.commit("pre-baseline develop history", {"README.md": "x\n"})
        files = {CHECK.SOURCE: GEN8, **signed_files(GEN8),
                 CHECK.SIGNED % "root": CATALOG.encoded(ROOT),
                 CHECK.BOUND["root"]: CATALOG.encoded(ROOT),
                 CHECK.BOUND["script"]: "# builder v1\n",
                 CHECK.BOUND["workflow"]: "name: release v1\n"}
        if baseline_on_main:
            baseline = repo.commit("baseline #425", files)
        else:
            repo.git("checkout", "-q", "-b", "side")
            baseline = repo.commit("baseline on a side branch", files)
            repo.git("checkout", "-q", "main")
            repo.commit("main moves on", {"README.md": "y\n"})
            repo.git("merge", "-q", "--no-ff", "side", "-m", "merge side")
        patcher = mock.patch.object(CHECK, "BASELINE", baseline)
        patcher.start()
        self.addCleanup(patcher.stop)
        return repo

    def verdict(self, repo, dispatch=True, head="HEAD"):
        return CHECK.reservation_problems(repo.path, head, dispatch=dispatch)

    def assert_accepts(self, repo, dispatch=True):
        self.assertEqual(self.verdict(repo, dispatch), [])

    def assert_refuses(self, repo, pattern, dispatch=True):
        problems = self.verdict(repo, dispatch)
        self.assertTrue(any(re.search(pattern, p) for p in problems), problems)

    # Accepted ---------------------------------------------------------------
    def test_renewal_8_9_10_and_rerun_and_unrelated_tooling_before_staging(self):
        repo = self.repo()
        repo.commit("tooling change before staging", {CHECK.BOUND["script"]: "# builder v2\n"})
        repo.commit("stage 8/9/10", {CHECK.SOURCE: staged()})
        self.assert_accepts(repo)
        repo.commit("unrelated change; re-dispatch", {"README.md": "z\n"})
        self.assert_accepts(repo)

    def test_revert_then_identical_reland(self):
        repo = self.repo()
        repo.commit("stage", {CHECK.SOURCE: staged()})
        repo.commit("revert", {CHECK.SOURCE: GEN8})
        repo.commit("re-land identical", {CHECK.SOURCE: staged()})
        self.assert_accepts(repo)

    def test_import_with_activation_flip_and_exact_payloads(self):
        repo = self.repo()
        repo.commit("stage", {CHECK.SOURCE: staged()})
        repo.commit("import 9/10", imported(staged()))
        self.assert_accepts(repo, dispatch=False)

    def test_rollback_after_import_does_not_free_the_signed_versions(self):
        repo = self.repo()
        repo.commit("stage", {CHECK.SOURCE: staged()})
        repo.commit("import", imported(staged()))
        repo.commit("restore old signed generation", {CHECK.SOURCE: GEN8, **signed_files(GEN8)})
        repo.commit("attempt dispatch against old generation", {CHECK.SOURCE: staged()})
        self.assert_refuses(repo, "checked-in .* version rolled back")

    def test_bound_files_must_be_present_when_staged(self):
        repo = self.repo()
        repo.git("rm", "-q", CHECK.BOUND["workflow"])
        repo.commit("stage without trusted workflow", {CHECK.SOURCE: staged()})
        self.assert_refuses(repo, "missing.*workflow")

    def test_dispatch_checks_worktree_before_renewal(self):
        repo = self.repo()
        repo.commit("stage", {CHECK.SOURCE: staged()})
        source = repo.path / CHECK.SOURCE
        with mock.patch.object(CATALOG, "preflight_renewal") as preflight:
            CHECK.preflight_dispatch(repo.path)
            preflight.assert_called_once_with(source, repo.path / "runtime/catalog/signed", mock.ANY)
            preflight.reset_mock()
            source.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(SystemExit, "differs from HEAD"):
                CHECK.preflight_dispatch(repo.path)
            preflight.assert_not_called()

    def test_develop_merge_intermediates_do_not_count(self):
        repo = self.repo()
        repo.git("checkout", "-q", "-b", "develop")
        repo.commit("develop draft", {CHECK.SOURCE: staged(**{"expires_unix.timestamp": 1798400000})})
        repo.commit("develop final", {CHECK.SOURCE: staged()})
        repo.git("checkout", "-q", "main")
        repo.git("merge", "-q", "--no-ff", "develop", "-m", "merge develop")
        self.assert_accepts(repo)

    # Refused: reuse and window binding --------------------------------------
    def test_changed_reuse_is_refused(self):
        cases = {
            "expiry change at staged v10": [staged(), staged(**{"expires_unix.timestamp": 1798600000})],
            "revert then changed reuse": [staged(), GEN8, staged(**{"expires_unix.snapshot": 1802100000})],
            "two PRs merged in turn": [staged(), staged(**{"expires_unix.timestamp": 1798700000})],
        }
        for label, sources in cases.items():
            with self.subTest(label):
                repo = self.repo()
                for i, source in enumerate(sources):
                    repo.commit("%s %d" % (label, i), {CHECK.SOURCE: source})
                self.assert_refuses(repo, r"v(9|10) was bound to different inputs")

    def test_bound_inputs_changed_inside_window_are_refused(self):
        for key in ("script", "workflow", "root"):
            with self.subTest(key):
                repo = self.repo()
                repo.commit("stage", {CHECK.SOURCE: staged()})
                value = CATALOG.encoded({**ROOT, "x": 1}) if key == "root" else "# changed\n"
                repo.commit("change %s while staged" % key, {CHECK.BOUND[key]: value})
                self.assert_refuses(repo, r"timestamp v10 was bound to different inputs|root changed")

    def test_import_does_not_legitimize_divergent_history(self):
        repo = self.repo()
        repo.commit("stage A", {CHECK.SOURCE: staged()})
        repo.commit("stage B", {CHECK.SOURCE: staged(**{"expires_unix.timestamp": 1798600000})})
        repo.commit("import B", imported(staged(**{"expires_unix.timestamp": 1798600000})))
        self.assert_refuses(repo, r"timestamp v10 was bound to different inputs", dispatch=False)

    def test_import_payload_mismatch_per_role(self):
        for role in ("targets", "snapshot", "timestamp"):
            with self.subTest(role):
                repo = self.repo()
                repo.commit("stage", {CHECK.SOURCE: staged()})
                files = imported(staged())
                path = CHECK.SIGNED % role
                value = json.loads(files[path])
                value["signed"]["expires_unix"] += 1
                files[path] = CATALOG.encoded(value)
                repo.commit("bad import", files)
                self.assert_refuses(repo, r"imported (%s|snapshot|timestamp) payload differs" % role,
                                    dispatch=False)

    # Refused: scope and preconditions ---------------------------------------
    def test_scope_refusals(self):
        cases = {
            "timestamp 9": (staged(**{"versions.timestamp": 9}), r"timestamp v9 is unavailable"),
            "targets staged": (staged(**{"versions.targets": 9}), r"targets changed"),
            "targets content at v8": (
                staged(targets={"infergrade/other": {"length": 2, "sha256": "b" * 64}}),
                r"targets v8 was bound to different inputs"),
            "root version": (staged(**{"versions.root": 2}), r"root changed"),
            "active source dispatched": (GEN8, r"dispatch requires a staged_candidate"),
            "only timestamp staged": (staged(**{"versions.snapshot": 8,
                                                "expires_unix.snapshot": 1792454400}),
                                      r"dispatch requires"),
            "bool version": (staged(**{"versions.timestamp": True}), r"unreadable catalog"),
        }
        for label, (source, pattern) in cases.items():
            with self.subTest(label):
                repo = self.repo()
                repo.commit(label, {CHECK.SOURCE: source})
                self.assert_refuses(repo, pattern)

    def test_history_preconditions(self):
        repo = self.repo()
        repo.commit("stage", {CHECK.SOURCE: staged()})
        shallow = self.work / "shallow"
        subprocess.run(["git", "clone", "-q", "--depth", "1", repo.path.resolve().as_uri(), str(shallow)],
                       env=repo.env, check=True, capture_output=True)
        self.assertEqual(CHECK.reservation_problems(shallow),
                         ["full, non-shallow git history is required"])
        self.assert_refuses(self.repo(baseline_on_main=False), r"not on the first-parent history")
        with mock.patch.object(CHECK, "BASELINE", "0" * 40):
            self.assert_refuses(repo, r"not on the first-parent history")
        self.assertEqual(CHECK.reservation_problems(self.work / "absent"),
                         ["full, non-shallow git history is required"])


if __name__ == "__main__":
    unittest.main()
