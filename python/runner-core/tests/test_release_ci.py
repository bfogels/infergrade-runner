import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch
from datetime import date, timedelta
from tempfile import TemporaryDirectory
from pathlib import Path

from scripts import check_public_release_readiness as readiness
from scripts.sync_versions import sync_versions
from scripts.check_public_release_readiness import (
    MAX_DESKTOP_PYTHON_AGE_DAYS,
    check_desktop_python_age,
    check_public_identity_hygiene,
    check_secret_filenames,
    main as check_public_release_readiness,
)
from scripts.check_release_tag import validate_release_tag
from scripts.check_version_bump import parse_release_version, validate_forward_version
from scripts.prepare_desktop_release_dmg import DEFAULT_PUBLIC_DMG_NAME, prepare_public_dmg
from scripts.verify_desktop_release_artifacts import main as verify_desktop_release_artifacts
from scripts.verify_desktop_update_endpoint import verify_manifest as verify_desktop_update_manifest_endpoint
from scripts.verify_release_images import (
    _linux_amd64_descriptor,
    parse_registry_prefix,
    verify_image,
)
from scripts.write_desktop_release_checksums import main as write_desktop_release_checksums
from scripts.write_desktop_update_manifest import main as write_desktop_update_manifest


ROOT = Path(__file__).resolve().parents[3]


def clean_worktree():
    """Report no uncommitted files, so that the suite also passes before a commit."""
    ask = readiness.run_git
    return patch.object(readiness, "run_git", lambda root, *args: "" if args[0] == "status" else ask(root, *args))


class ReleaseCiTests(unittest.TestCase):
    def test_desktop_release_workflow_verifies_public_updater_reachability(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertIn("Verify published desktop release", workflow)
        self.assertIn("verify_desktop_update_endpoint.py", workflow)
        self.assertIn('--expected-version "$DESKTOP_VERSION"', workflow)

    def test_signed_index_smoke_uses_the_updater_without_signing_credentials(self):
        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        job = workflow.split("  macos-index-smoke:", 1)[1].split("  publish-release:", 1)[0]
        self.assertIn("needs: macos-preview", job)
        self.assertIn("infergrade-runner-desktop-macos-" + "${{ github.sha }}", job)
        self.assertIn("smoke_signed_mac_index.py", job)
        self.assertEqual(job.count("--check-packaged-ca"), 2)
        self.assertEqual(job.count("codesign --verify --deep --strict"), 2)
        self.assertNotIn("secrets.", job)
        self.assertNotIn("continue-on-error", job)

    def test_desktop_release_signs_embedded_python_before_notarization(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")
        build_script = (ROOT / "scripts" / "build_desktop_runner.sh").read_text(encoding="utf-8")

        self.assertIn("Install Developer ID certificate for embedded runtime signing", workflow)
        self.assertIn("security set-key-partition-list", workflow)
        self.assertIn('security list-keychains -d user -s "$keychain_path"', workflow)
        self.assertIn("::add-mask::$keychain_password", workflow)
        self.assertIn("INFERGRADE_RELEASE_KEYCHAIN_PASSWORD=$keychain_password", workflow)
        self.assertIn("security unlock-keychain", workflow)
        self.assertIn('-p "$INFERGRADE_RELEASE_KEYCHAIN_PASSWORD"', workflow)
        self.assertIn("Remove temporary signing keychain", workflow)
        self.assertIn("sign_desktop_macos_runtime.py", build_script)
        self.assertIn(
            'MACOS_CODESIGN_IDENTITY="${INFERGRADE_MACOS_CODESIGN_IDENTITY:-$MACOS_SIGNING_IDENTITY}"',
            build_script,
        )
        self.assertIn('--identity "$MACOS_CODESIGN_IDENTITY"', build_script)
        self.assertIn('node scripts/prepare-sidecar.mjs', build_script)
        self.assertIn('"$APP_DIR/node_modules/.bin/tauri" build', build_script)

    def test_desktop_update_endpoint_requires_anonymous_manifest_and_archive_access(self):
        class Response:
            status = 200

            def __init__(self, body=b""):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, size=-1):
                return self.body if size is None or size < 0 else self.body[:size]

        requests = []

        def opener(request, timeout=0):
            requests.append((request.full_url, request.get_method(), request.headers, timeout))
            if request.headers.get("Range"):
                return Response()
            return Response(
                json.dumps(
                    {
                        "version": "0.3.36",
                        "platforms": {
                            "darwin-aarch64": {
                                "signature": "signed",
                                "url": "https://downloads.example.test/InferGrade.Runner.app.tar.gz",
                            }
                        },
                    }
                ).encode("utf-8")
            )

        manifest = verify_desktop_update_manifest_endpoint(
            "https://downloads.example.test/latest.json", "0.3.36", opener=opener, sleeper=lambda _delay: None
        )

        self.assertEqual(manifest["version"], "0.3.36")
        self.assertEqual([request[1] for request in requests], ["GET", "GET"])
        self.assertEqual(requests[1][2].get("Range"), "bytes=0-0")
        self.assertTrue(all("Authorization" not in request[2] for request in requests))

    def test_desktop_update_endpoint_rejects_version_drift(self):
        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({"version": "0.3.35", "platforms": {"darwin-aarch64": {}}}).encode("utf-8")

        with self.assertRaises(SystemExit) as raised:
            verify_desktop_update_manifest_endpoint(
                "https://downloads.example.test/latest.json", "0.3.36", opener=lambda *_args, **_kwargs: Response()
            )
        self.assertIn("version mismatch", str(raised.exception))

    def test_desktop_update_endpoint_retries_archive_propagation(self):
        class Response:
            status = 200

            def __init__(self, body=b""):
                self.body = body

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, size=-1):
                return self.body if size is None or size < 0 else self.body[:size]

        artifact_attempts = 0
        delays = []

        def opener(request, timeout=0):
            nonlocal artifact_attempts
            if request.headers.get("Range"):
                artifact_attempts += 1
                if artifact_attempts == 1:
                    raise OSError("release asset is still propagating")
                return Response(b"a")
            return Response(json.dumps({
                "version": "0.3.36",
                "platforms": {"darwin-aarch64": {
                    "signature": "signed",
                    "url": "https://downloads.example.test/InferGrade.Runner.app.tar.gz",
                }},
            }).encode("utf-8"))

        verify_desktop_update_manifest_endpoint(
            "https://downloads.example.test/latest.json",
            "0.3.36",
            opener=opener,
            attempts=2,
            sleeper=delays.append,
        )

        self.assertEqual(artifact_attempts, 2)
        self.assertEqual(delays, [1])

    def test_release_bundle_workflow_runs_only_for_version_tags_or_manual_dispatch(self):
        workflow = (ROOT / ".github" / "workflows" / "release-bundle.yml").read_text(encoding="utf-8")

        self.assertIn('tags:\n      - "v*"', workflow)
        self.assertIn("workflow_dispatch:", workflow)
        self.assertNotIn("branches:", workflow)
        self.assertIn("./scripts/build_release_bundle.sh", workflow)
        self.assertIn("actions/upload-artifact@", workflow)
        self.assertIn("infergrade-runner-release-${{ steps.release_bundle.outputs.release_version }}", workflow)
        self.assertIn("retention-days: 7", workflow)
        self.assertIn("inputs.include_image_archives && 180 || 30", workflow)

    def test_tagged_publish_workflows_fail_closed_on_release_identity(self):
        for filename in ("release-bundle.yml", "publish-contract-bundle.yml", "publish-containers.yml"):
            workflow = (ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
            self.assertIn("fetch-depth: 0", workflow)
            self.assertIn("if: github.ref_type == 'tag'", workflow)
            self.assertIn(
                'check_release_tag.py --tag "$GITHUB_REF_NAME" --commit "$GITHUB_SHA" --main-ref origin/main',
                workflow,
            )

    def test_release_tag_validator_checks_version_and_main_ancestry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.check_call(["git", "init", "-b", "main"], cwd=root, stdout=subprocess.DEVNULL)
            subprocess.check_call(["git", "config", "user.email", "runner-tests@example.invalid"], cwd=root)
            subprocess.check_call(["git", "config", "user.name", "Runner Tests"], cwd=root)
            (root / "VERSION").write_text("0.3.36\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "VERSION"], cwd=root)
            subprocess.check_call(["git", "commit", "-m", "release"], cwd=root, stdout=subprocess.DEVNULL)
            main_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()

            validate_release_tag("v0.3.36", root=root, commit=main_commit, main_ref="main")
            with self.assertRaisesRegex(ValueError, "does not match VERSION"):
                validate_release_tag("v0.3.37", root=root)

            subprocess.check_call(["git", "checkout", "-b", "unmerged"], cwd=root, stdout=subprocess.DEVNULL)
            (root / "extra.txt").write_text("not on main\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "extra.txt"], cwd=root)
            subprocess.check_call(["git", "commit", "-m", "unmerged"], cwd=root, stdout=subprocess.DEVNULL)
            unmerged_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            with self.assertRaisesRegex(ValueError, "must point to main history"):
                validate_release_tag("v0.3.36", root=root, commit=unmerged_commit, main_ref="main")

    def test_release_bundle_script_defaults_to_version(self):
        script = (ROOT / "scripts" / "build_release_bundle.sh").read_text(encoding="utf-8")

        self.assertIn('VERSION_TAG="${INFERGRADE_RELEASE_VERSION:-$(<"${ROOT_DIR}/VERSION")}"', script)
        self.assertIn("python3 ./scripts/check_versions.py", script)
        self.assertIn('python3 ./scripts/export_release_bundle.py --release-version "${VERSION_TAG}"', script)
        self.assertNotIn("0.1.0-preview", script)

    def test_release_image_scripts_default_to_version(self):
        for relative_path in ("scripts/build_release_images.sh", "scripts/export_release_images.sh"):
            script = (ROOT / relative_path).read_text(encoding="utf-8")
            self.assertIn('VERSION_TAG="${INFERGRADE_IMAGE_TAG:-$(<"${ROOT_DIR}/VERSION")}"', script)
            self.assertNotIn("0.1.0-preview", script)
        build_script = (ROOT / "scripts" / "build_release_images.sh").read_text(encoding="utf-8")
        self.assertIn('-t "ghcr.io/bfogels/${name}:${VERSION_TAG}"', build_script)

    def test_full_gate_clears_developer_capability_image_overrides(self):
        script = (ROOT / "scripts" / "test_all.sh").read_text(encoding="utf-8")

        for variable in (
            "INFERGRADE_IFEVAL_IMAGE",
            "INFERGRADE_EVALPLUS_IMAGE",
            "INFERGRADE_MMLU_PRO_IMAGE",
            "INFERGRADE_GPQA_IMAGE",
            "INFERGRADE_LONGBENCH_V2_IMAGE",
            "INFERGRADE_BFCL_IMAGE",
            "INFERGRADE_REPOSITORY_EDIT_IMAGE",
        ):
            self.assertIn(variable, script)

    def test_release_image_verifier_is_anonymous_and_checks_every_image(self):
        script = (ROOT / "scripts" / "verify_release_images.sh").read_text(encoding="utf-8")
        verifier = (ROOT / "scripts" / "verify_release_images.py").read_text(encoding="utf-8")
        self.assertIn("verify_release_images.py", script)
        self.assertNotIn("docker manifest inspect", script)
        self.assertIn("/token?", verifier)
        self.assertIn("Docker-Content-Digest".lower(), verifier.lower())
        for image in (
            "infergrade-runner-core",
            "infergrade-llama-cpp",
            "infergrade-ifeval",
            "infergrade-evalplus",
            "infergrade-mmlu-pro",
            "infergrade-gpqa",
            "infergrade-longbench-v2",
            "infergrade-bfcl",
            "infergrade-repository-edit",
        ):
            self.assertIn(image, verifier)

    def test_release_image_verifier_selects_linux_amd64_from_oci_index(self):
        self.assertEqual(parse_registry_prefix("https://ghcr.io/bfogels/"), ("ghcr.io", "bfogels"))
        descriptor = _linux_amd64_descriptor(
            {
                "manifests": [
                    {"digest": "sha256:arm", "platform": {"os": "linux", "architecture": "arm64"}},
                    {"digest": "sha256:amd", "platform": {"os": "linux", "architecture": "amd64"}},
                ]
            }
        )
        self.assertEqual(descriptor["digest"], "sha256:amd")

    def test_release_image_verifier_rejects_index_without_linux_amd64(self):
        with self.assertRaisesRegex(ValueError, "linux/amd64"):
            _linux_amd64_descriptor(
                {"manifests": [{"digest": "sha256:arm", "platform": {"os": "linux", "architecture": "arm64"}}]}
            )

    def test_release_image_verifier_rejects_platform_digest_drift(self):
        token_payload = ({"token": "anonymous-token"}, {})
        index_payload = (
            {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {"digest": "sha256:expected", "platform": {"os": "linux", "architecture": "amd64"}}
                ],
            },
            "sha256:index",
        )
        platform_payload = ({"config": {"digest": "sha256:config"}}, "sha256:different")
        with patch("scripts.verify_release_images._json_request", return_value=token_payload), patch(
            "scripts.verify_release_images._manifest_request", side_effect=[index_payload, platform_payload]
        ):
            with self.assertRaisesRegex(ValueError, "digest drifted"):
                verify_image("ghcr.io", "bfogels", "infergrade-runner-core", "0.3.37")

    def test_release_image_verifier_requires_arm64_for_capability_images(self):
        token_payload = ({"token": "anonymous-token"}, {})
        index_payload = (
            {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {"digest": "sha256:amd", "platform": {"os": "linux", "architecture": "amd64"}}
                ],
            },
            "sha256:index",
        )
        platform_payload = ({"config": {"digest": "sha256:config-amd"}}, "sha256:amd")
        with patch("scripts.verify_release_images._json_request", return_value=token_payload), patch(
            "scripts.verify_release_images._manifest_request",
            side_effect=[index_payload, platform_payload],
        ):
            with self.assertRaisesRegex(ValueError, "linux/arm64"):
                verify_image("ghcr.io", "bfogels", "infergrade-evalplus", "0.3.46")

    def test_release_image_verifier_accepts_both_capability_platforms(self):
        token_payload = ({"token": "anonymous-token"}, {})
        index_payload = (
            {
                "mediaType": "application/vnd.oci.image.index.v1+json",
                "manifests": [
                    {"digest": "sha256:amd", "platform": {"os": "linux", "architecture": "amd64"}},
                    {"digest": "sha256:arm", "platform": {"os": "linux", "architecture": "arm64"}},
                ],
            },
            "sha256:index",
        )
        with patch("scripts.verify_release_images._json_request", return_value=token_payload), patch(
            "scripts.verify_release_images._manifest_request",
            side_effect=[
                index_payload,
                ({"config": {"digest": "sha256:config-amd"}}, "sha256:amd"),
                ({"config": {"digest": "sha256:config-arm"}}, "sha256:arm"),
            ],
        ):
            proof = verify_image("ghcr.io", "bfogels", "infergrade-evalplus", "0.3.46")

        self.assertEqual(
            proof.platform_manifest_digests,
            {"amd64": "sha256:amd", "arm64": "sha256:arm"},
        )

    def test_ci_checks_version_sync_before_running_tests(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

        self.assertIn("os: [ubuntu-latest, macos-latest, windows-latest]", workflow)

        self.assertIn("python3 ./scripts/sync_versions.py --check", workflow)
        self.assertIn("python3 ./scripts/check_versions.py", workflow)
        self.assertIn("python3 ./scripts/check_llama_cpp_runtime_policy.py", workflow)
        self.assertIn("fetch-depth: 0", workflow)
        self.assertNotIn("git fetch origin main", workflow)
        self.assertIn("git diff --quiet origin/main...HEAD -- VERSION", workflow)
        self.assertIn("VERSION is unchanged; this is a version-neutral source promotion.", workflow)
        self.assertIn("python3 ./scripts/check_version_bump.py --base-ref origin/main", workflow)

    def test_linux_package_index_updates_have_bounded_official_mirror_fallbacks(self):
        for filename in (
            "ci.yml",
            "desktop-platform-smoke.yml",
            "desktop-runner-release.yml",
        ):
            workflow = (ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
            with self.subTest(filename=filename):
                self.assertIn("timeout --kill-after=15s 180s apt-get", workflow)
                self.assertIn("timeout --kill-after=15s 240s apt-get", workflow)
                self.assertIn("/etc/apt/apt-mirrors.txt", workflow)
                self.assertIn("/etc/apt/sources.list", workflow)
                self.assertIn("/etc/apt/sources.list.d/ubuntu.sources", workflow)
                self.assertIn(
                    "for source_file in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources",
                    workflow,
                )
                self.assertIn('if [ -f "$source_file" ]; then', workflow)
                self.assertIn("https://archive.ubuntu.com/ubuntu", workflow)
                self.assertIn("Hosted mirror stalled", workflow)

    def test_ci_linux_dependency_install_has_its_own_bounded_mirror_fallback(self):
        workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("timeout-minutes: 30", workflow)
        self.assertIn("install_packages 480 1", workflow)
        self.assertIn("install_packages 720 3", workflow)
        self.assertIn("Hosted mirror stalled during package download", workflow)
        self.assertIn("timeout --kill-after=15s 240s apt-get", workflow)
        self.assertIn("timeout --kill-after=15s 120s dpkg --configure -a", workflow)

    def test_desktop_smoke_dependency_install_has_bounded_mirror_fallback(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-platform-smoke.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("timeout-minutes: 30", workflow)
        self.assertIn("install_packages 480 1", workflow)
        self.assertIn("install_packages 720 3", workflow)
        self.assertIn("Hosted mirror stalled during desktop dependency download", workflow)
        self.assertIn("timeout --kill-after=15s 240s apt-get", workflow)
        self.assertIn("timeout --kill-after=15s 120s dpkg --configure -a", workflow)

    def test_desktop_release_dependency_install_has_bounded_mirror_fallback(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("timeout-minutes: 30", workflow)
        self.assertIn("install_packages 480 1", workflow)
        self.assertIn("install_packages 720 3", workflow)
        self.assertIn("Hosted mirror stalled during release dependency download", workflow)
        self.assertIn("timeout --kill-after=15s 240s apt-get", workflow)
        self.assertIn("timeout --kill-after=15s 120s dpkg --configure -a", workflow)

    def test_linux_package_install_smoke_bounds_local_deb_install(self):
        script = (ROOT / "scripts" / "smoke_desktop_linux_packages.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            'timeout --kill-after=15s 180s apt-get install -y "$deb_path"',
            script,
        )

    def test_release_version_guard_requires_strict_semver_forward_progress(self):
        self.assertEqual(parse_release_version("0.3.36"), (0, 3, 36))
        validate_forward_version("0.3.37", "0.3.36")
        validate_forward_version("0.4.0", "0.3.36")

        for current in ("0.3.36", "0.3.35", "0.2.99"):
            with self.subTest(current=current):
                with self.assertRaisesRegex(ValueError, "must move forward"):
                    validate_forward_version(current, "0.3.36")

        for malformed in ("v0.3.37", "0.3", "0.3.37-beta", "01.2.3"):
            with self.subTest(malformed=malformed):
                with self.assertRaisesRegex(ValueError, "MAJOR.MINOR.PATCH"):
                    parse_release_version(malformed)

    def test_validation_workflows_scope_branches_and_cancel_superseded_runs(self):
        for filename in ("ci.yml", "secret-scan.yml"):
            workflow = (ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
            self.assertIn("push:\n    branches:\n      - main\n      - develop", workflow)
            self.assertIn("pull_request:\n    branches:\n      - main\n      - develop", workflow)
            self.assertIn("github.event.pull_request.number || github.ref", workflow)
            self.assertIn("cancel-in-progress: true", workflow)
            self.assertIn("timeout-minutes:", workflow)

    def test_workflow_actions_are_commit_pinned_and_validation_checkouts_drop_credentials(self):
        workflow_paths = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
        for path in workflow_paths:
            workflow = path.read_text(encoding="utf-8")
            for line in workflow.splitlines():
                if "uses:" not in line:
                    continue
                self.assertRegex(
                    line,
                    r"uses:\s+[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*@[0-9a-f]{40}\s+#\s+\S+",
                    msg=f"unpinned action in {path.name}: {line.strip()}",
                )
        for filename in ("ci.yml", "secret-scan.yml"):
            workflow = (ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
            self.assertEqual(workflow.count("persist-credentials: false"), workflow.count("actions/checkout@"))

    def test_official_file_actions_use_the_reviewed_node24_generations(self):
        workflows = "\n".join(
            path.read_text(encoding="utf-8")
            for path in sorted((ROOT / ".github" / "workflows").glob("*.yml"))
        )
        reviewed_actions = {
            "actions/cache": ("55cc8345863c7cc4c66a329aec7e433d2d1c52a9", "v6.1.0"),
            "actions/checkout": ("3d3c42e5aac5ba805825da76410c181273ba90b1", "v7.0.1"),
            "actions/setup-node": ("820762786026740c76f36085b0efc47a31fe5020", "v7.0.0"),
            "actions/setup-python": ("5fda3b95a4ea91299a34e894583c3862153e4b97", "v7.0.0"),
            "actions/upload-artifact": ("043fb46d1a93c77aae656e7c1c64a875d1fc6a0a", "v7.0.1"),
            "actions/download-artifact": ("3e5f45b2cfb9172054b4087a40e8e0b5a5461e7c", "v8.0.1"),
        }
        for action, (commit, version) in reviewed_actions.items():
            self.assertIn(f"{action}@{commit} # {version}", workflows)
            for line in workflows.splitlines():
                if f"uses: {action}@" in line:
                    self.assertIn(f"{action}@{commit} # {version}", line)

    def test_public_dependency_automation_and_code_ownership_are_declared(self):
        codeowners = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
        dependabot = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")

        self.assertIn("* @bfogels", codeowners)
        for ecosystem in ("cargo", "npm", "github-actions"):
            self.assertIn(f"package-ecosystem: {ecosystem}", dependabot)
        self.assertIn("directory: /apps/desktop-runner", dependabot)
        self.assertEqual(dependabot.count("target-branch: develop"), 3)
        self.assertEqual(dependabot.count("interval: monthly"), 3)
        self.assertEqual(dependabot.count("open-pull-requests-limit: 3"), 3)
        for group in ("cargo-minor-patch", "desktop-minor-patch", "actions-minor-patch"):
            self.assertIn(group, dependabot)

    def test_workspace_uses_one_authoritative_cargo_lock(self):
        lockfiles = subprocess.check_output(
            ["git", "ls-files", "*Cargo.lock"],
            cwd=ROOT,
            text=True,
        ).splitlines()
        self.assertEqual(lockfiles, ["Cargo.lock"])

    def test_llama_cpp_intake_is_read_only_advisory_automation(self):
        workflow = (ROOT / ".github" / "workflows" / "llama-cpp-runtime-intake.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn('cron: "17 9 * * *"', workflow)
        self.assertIn('cron: "47 9 * * 0"', workflow)
        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn('endpoint="latest"', workflow)
        self.assertIn('endpoint="tags/${REQUESTED_RELEASE_TAG}"', workflow)
        self.assertIn("REQUESTED_RELEASE_TAG: ${{ inputs.release_tag }}", workflow)
        self.assertIn("scripts/check_llama_cpp_runtime_policy.py", workflow)
        self.assertIn("actions/upload-artifact@", workflow)
        self.assertIn("verify_candidate_assets:", workflow)
        self.assertIn("release_tag:", workflow)
        self.assertIn("scripts/verify_llama_cpp_release_asset.py", workflow)
        self.assertIn("Restore archive receipts for this exact release and verifier", workflow)
        self.assertIn("Verify all official candidate archives once", workflow)
        self.assertIn("Run tiny legacy model-load canary", workflow)
        self.assertIn("Run exact MiniCPM5 recent-architecture canary", workflow)
        self.assertIn("scripts/verify_llama_cpp_model_canary.py", workflow)
        self.assertIn("runtime-intake/archive-receipts/legacy-control.json", workflow)
        self.assertIn("runtime-intake/archive-receipts/minicpm5-tokenizer.json", workflow)
        self.assertIn("--canary-id minicpm5_tokenizer", workflow)
        self.assertIn('runtime/llama_cpp_release_policy.json', workflow)
        self.assertIn('receipt_args+=(--model-canary-receipt "${receipt}")', workflow)
        self.assertIn("github.event.schedule == '47 9 * * 0'", workflow)
        self.assertIn("steps.archive-cache.outputs.cache-hit != 'true'", workflow)
        self.assertIn("runtime-intake/archive-receipts/macos-arm64.json", workflow)
        self.assertIn("runtime-intake/archive-receipts/ubuntu-x64.json", workflow)
        self.assertIn("runtime-intake/archive-receipts/windows-cpu-x64.json", workflow)
        self.assertIn("receipt_args+=(--archive-receipt", workflow)
        self.assertIn("platform: macos-arm64", workflow)
        self.assertIn("platform: ubuntu-x64", workflow)
        self.assertIn("platform: windows-cpu-x64", workflow)
        self.assertIn("--run-version-smoke", workflow)
        self.assertIn("--retain-archive", workflow)
        self.assertIn("scripts/write_runtime_candidate_manifest.py", workflow)
        self.assertIn("--bin materialize-runtime-candidate", workflow)
        self.assertIn("--receipt-output", workflow)
        self.assertIn("Upload immutable materialization receipt", workflow)
        self.assertIn("summarize-candidate-evidence:", workflow)
        self.assertIn("needs: [inspect, verify-candidate-assets]", workflow)
        self.assertIn("Build candidate evidence ladder", workflow)
        self.assertIn('archive_args+=(--archive-receipt "${receipt}")', workflow)
        self.assertIn(
            'materialization_args+=(--materialization-receipt "${receipt}")',
            workflow,
        )
        self.assertIn('canary_args+=(--model-canary-receipt "${receipt}")', workflow)
        self.assertIn(
            'qualification_args+=(--benchmark-qualification "${qualification}")',
            workflow,
        )
        self.assertIn("candidate-evidence-ladder.json", workflow)
        self.assertIn("candidate-evidence-ladder.md", workflow)
        self.assertIn("Upload candidate evidence ladder", workflow)
        self.assertIn("matrix.platform != 'windows-cpu-x64'", workflow)
        self.assertNotIn("contents: write", workflow)
        self.assertNotIn("pull-requests: write", workflow)
        self.assertNotIn("model_compatibility_verified: true", workflow)
        self.assertNotIn("issues: write", workflow)
        self.assertIn("--stable-releases-json runtime-intake/stable-releases.json", workflow)
        self.assertIn("--issue-markdown runtime-intake/update-due.md", workflow)
        self.assertIn("--canary-id lfm3_recent", workflow)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
    def test_runtime_tracking_issue_opens_once_refreshes_and_closes(self):
        workflow = (ROOT / ".github/workflows/llama-cpp-update-tracking.yml").read_text(encoding="utf-8")
        # Writes issues and nothing else, runs no repository code, and follows
        # only the scheduled intake on main, never a hand-picked release.
        self.assertIn("permissions: {}", workflow)
        self.assertEqual([line.strip() for line in workflow.splitlines() if line.strip().endswith(": write")],
                         ["issues: write"])
        self.assertNotIn("actions/checkout", workflow)
        self.assertIn('workflows: ["llama.cpp Runtime Intake"]', workflow)
        for guard in ("event == 'schedule'", "head_branch == 'main'"):
            self.assertIn("github.event.workflow_run." + guard, workflow)
        # A failed intake has no report, so only the failing-intake issue may act on it.
        self.assertIn("""contains(fromJSON('["success","failure","timed_out"]'), github.event.workflow_run.conclusion)""", workflow)
        for name in ("Download intake report", "Open, refresh or close the tracking issue"):
            after = workflow.split(f"- name: {name}\n", 1)[1].split("\n", 1)[0]
            self.assertEqual(after.strip(), "if: ${{ !cancelled() && github.event.workflow_run.conclusion == 'success' }}")
        step = workflow.split("- name: Open, refresh or close the tracking issue", 1)[1]
        title = step.split("TITLE: ", 1)[1].split("\n", 1)[0]
        script = textwrap.dedent(step.split("run: |\n", 1)[1].split("\n\n", 1)[0])
        # Stands in for GitHub: only the bot's real login matches, as it does there.
        fake = """#!/usr/bin/env bash
if [[ "$1 $2" == "issue list" ]]; then
  author= ; filter=
  while [[ $# -gt 0 ]]; do case "$1" in --author) author="$2" ;; --jq) filter="$2" ;; esac; shift; done
  [[ "$author" == "github-actions[bot]" ]] || { echo '[]' | jq -r "$filter"; exit; }
  jq -r "$filter" issues.json
else echo "$1 $2 $3" >> calls.txt; fi
"""
        ours, other = {"number": 7, "title": title}, {"number": 3, "title": "something else"}
        for due, issues, expected in (
            (True, [other], ["issue create --title"]),
            (True, [other, ours], ["issue edit 7"]),
            (False, [other, ours], ["issue close 7"]),
            (False, [other], []),
        ):
            with self.subTest(due=due, issues=issues), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "gh").write_text(fake, encoding="utf-8")
                (folder / "gh").chmod(0o755)
                (folder / "issues.json").write_text(json.dumps(issues), encoding="utf-8")
                (folder / "runtime-intake").mkdir()
                (folder / "runtime-intake" / "report.json").write_text("{}", encoding="utf-8")
                if due:
                    (folder / "runtime-intake" / "update-due.md").write_text("due", encoding="utf-8")
                environment = {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "TITLE": title}
                subprocess.run(["bash", "-e", "-c", script], cwd=folder, env=environment, check=True)
                calls = folder / "calls.txt"
                self.assertEqual(calls.read_text().splitlines() if calls.exists() else [], expected)

    def test_intake_steps_that_can_hang_fail_before_the_job_limit(self):
        # GitHub reports a job over its limit as "cancelled", which tracking ignores.
        workflow = (ROOT / ".github/workflows/llama-cpp-runtime-intake.yml").read_text(encoding="utf-8")
        job = workflow.split("\n  inspect:\n", 1)[1].split("\n  verify-candidate-assets:\n", 1)[0]
        job_limit = int(re.search(r"^    timeout-minutes: (\d+)$", job, re.M).group(1))
        limited = 0
        for step in job.split("\n      - name: ")[1:]:
            if re.search(r"^        uses: |\bcurl |\bgh api |python3 scripts/verify_llama_cpp_", step, re.M):
                limit = re.search(r"^        timeout-minutes: (\d+)$", step, re.M)
                self.assertIsNotNone(limit, step.split("\n", 1)[0])
                limited += int(limit.group(1))
        self.assertGreater(limited, 0)
        self.assertLess(limited, job_limit)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
    def test_failing_intake_opens_one_issue_and_closes_it_after_a_good_run(self):
        workflow = (ROOT / ".github/workflows/llama-cpp-update-tracking.yml").read_text(encoding="utf-8")
        step = workflow.split("- name: Open or close the failing-intake issue", 1)[1]
        title = step.split("TITLE: ", 1)[1].split("\n", 1)[0]
        script = textwrap.dedent(step.split("run: |\n", 1)[1].split("\n\n", 1)[0])
        fake = """#!/usr/bin/env bash
if [[ "$1 $2" == "issue list" ]]; then
  while [[ $# -gt 0 ]]; do [[ "$1" == --jq ]] && filter="$2"; shift; done
  jq -r "$filter" issues.json
else echo "$1 $2 $3" >> calls.txt; fi
"""
        ours, other = {"number": 8, "title": title}, {"number": 3, "title": "llama.cpp runtime update due"}
        for conclusion, issues, expected in (
            ("failure", [other], ["issue create --title"]),
            ("timed_out", [other, ours], ["issue edit 8"]),
            ("success", [other, ours], ["issue close 8"]),
            ("success", [other], []),
        ):
            with self.subTest(conclusion=conclusion, issues=issues), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "gh").write_text(fake, encoding="utf-8")
                (folder / "gh").chmod(0o755)
                (folder / "issues.json").write_text(json.dumps(issues), encoding="utf-8")
                environment = {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "TITLE": title,
                               "CONCLUSION": conclusion, "RUN_URL": "https://example.test/run"}
                subprocess.run(["bash", "-e", "-c", script], cwd=folder, env=environment, check=True)
                calls = folder / "calls.txt"
                self.assertEqual(calls.read_text().splitlines() if calls.exists() else [], expected)

    @unittest.skipUnless(shutil.which("bash") and shutil.which("jq"), "needs bash and jq")
    def test_stable_release_lookup_skips_only_missing_releases(self):
        workflow = (ROOT / ".github/workflows/llama-cpp-runtime-intake.yml").read_text(encoding="utf-8")
        step = workflow.split("- name: Fetch stable release dates", 1)[1]
        script = textwrap.dedent(step.split("run: |\n", 1)[1].split("\n\n", 1)[0])
        fake = """#!/usr/bin/env bash
case "$2" in
  *matching-refs*) printf 'refs/tags/v1.0.0\\nrefs/tags/v1.0.0-rc1\\nrefs/tags/v0.1.0\\nrefs/tags/v1.1.0\\n' ;;
  */v0.1.0) echo 'gh: Not Found (HTTP 404)' >&2; exit 1 ;;
  */v1.1.0) [[ -z "$BROKEN" ]] || { echo 'gh: Server Error (HTTP 502)' >&2; exit 1; }; echo '{"tag_name":"v1.1.0"}' ;;
  *) echo "{\\"tag_name\\":\\"${2##*/}\\"}" ;;
esac
"""
        for broken in ("", "yes"):
            with self.subTest(broken=broken), TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "gh").write_text(fake, encoding="utf-8")
                (folder / "gh").chmod(0o755)
                (folder / "runtime-intake").mkdir()
                environment = {**os.environ, "PATH": f"{folder}:{os.environ['PATH']}", "BROKEN": broken}
                done = subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=folder, env=environment,
                                      capture_output=True, text=True)
                self.assertEqual(done.returncode != 0, bool(broken), done.stderr)
                if not broken:
                    found = json.loads((folder / "runtime-intake/stable-releases.json").read_text(encoding="utf-8"))
                    self.assertEqual([row["tag_name"] for row in found], ["v1.0.0", "v1.1.0"])

    def test_runtime_catalog_preflight_precedes_both_signing_environments(self):
        release = (ROOT / ".github/workflows/runtime-catalog-release.yml").read_text(encoding="utf-8")
        gate, signing = release.split("\n  sign-content:", 1)
        self.assertIn("fetch-depth: 0", gate)
        self.assertIn("persist-credentials: false", gate)
        self.assertNotIn("environment:", gate)
        self.assertNotIn("secrets.", gate)
        self.assertNotIn("continue-on-error", gate)
        command = "python3 -I -B scripts/check_catalog_reservations.py"
        self.assertEqual(release.count(command), 1)
        self.assertIn(f"        run: {command}", gate.splitlines())
        self.assertLess(gate.index('test "$(git rev-parse HEAD)" = "$GITHUB_SHA"'), gate.index(command))
        content, timestamp = signing.split("\n  sign-timestamp:", 1)
        self.assertIn("needs: trusted-main", content)
        self.assertIn("needs: sign-content", timestamp)

    def test_runtime_catalog_workflows_keep_online_role_authority_separate(self):
        release = (ROOT / ".github" / "workflows" / "runtime-catalog-release.yml").read_text(
            encoding="utf-8"
        )
        refresh = (
            ROOT / ".github" / "workflows" / "runtime-catalog-timestamp-refresh.yml"
        ).read_text(encoding="utf-8")

        self.assertIn("environment: runtime-catalog-release", release)
        self.assertIn("environment: runtime-catalog-timestamp", release)
        content_job, timestamp_job = release.split("  sign-timestamp:", 1)
        self.assertIn("INFERGRADE_RUNTIME_TARGETS_PRIVATE_KEY", content_job)
        self.assertIn("INFERGRADE_RUNTIME_SNAPSHOT_PRIVATE_KEY", content_job)
        self.assertNotIn("INFERGRADE_RUNTIME_TIMESTAMP_PRIVATE_KEY", content_job)
        self.assertIn("INFERGRADE_RUNTIME_TIMESTAMP_PRIVATE_KEY", timestamp_job)
        self.assertNotIn("INFERGRADE_RUNTIME_TARGETS_PRIVATE_KEY", timestamp_job)
        self.assertNotIn("INFERGRADE_RUNTIME_SNAPSHOT_PRIVATE_KEY", timestamp_job)
        for workflow in (release, refresh):
            self.assertIn("if: github.ref == 'refs/heads/main'", workflow)
            self.assertIn("ref: main", workflow)
            self.assertIn("persist-credentials: false", workflow)
            self.assertIn("permissions:\n  contents: read", workflow)
            self.assertNotIn("contents: write", workflow)
            self.assertNotIn("pull_request_target", workflow)
        self.assertIn("build-targets-snapshot", release)
        self.assertIn("build-timestamp", release)
        self.assertIn("assemble-generation", release)
        self.assertNotIn("schedule:", release)

    def test_daily_runtime_catalog_monitor_has_no_signing_authority(self):
        monitor = (
            ROOT / ".github" / "workflows" / "runtime-catalog-timestamp-refresh.yml"
        ).read_text(encoding="utf-8")
        self.assertIn('cron: "41 8 * * *"', monitor)
        self.assertIn("workflow_dispatch:", monitor)
        self.assertIn('test "$(git rev-parse HEAD)" = "$GITHUB_SHA"', monitor)
        self.assertIn("runtime/catalog/roots/production-v1.json", monitor)
        self.assertIn("assemble-generation", monitor)
        self.assertIn("check-expiry", monitor)
        self.assertIn("--warning-seconds 1209600", monitor)
        self.assertIn("--critical-seconds 604800", monitor)
        self.assertIn("set -euo pipefail", monitor.split("Report role expiry", 1)[1])
        for marker in (
            "environment:", "secrets.", "_PRIVATE_KEY", "refresh-timestamp",
            "build-timestamp", "build-online", "upload-artifact", "inputs.force",
            "continue-on-error",
        ):
            with self.subTest(marker=marker):
                self.assertNotIn(marker, monitor)

    def test_publish_container_workflow_defaults_to_version_file_at_runtime(self):
        workflow = (ROOT / ".github" / "workflows" / "publish-containers.yml").read_text(encoding="utf-8")

        self.assertIn('default: ""', workflow)
        self.assertIn('image_tag="$(cat VERSION)"', workflow)
        self.assertIn("platforms: linux/amd64,linux/arm64", workflow)
        self.assertIn("platforms: ${{ matrix.platforms }}", workflow)
        self.assertNotIn("0.1.31-preview", workflow)

    def test_publish_container_workflow_reuses_unchanged_images(self):
        workflow = (ROOT / ".github" / "workflows" / "publish-containers.yml").read_text(encoding="utf-8")

        self.assertIn("scripts/container_input_digest.py", workflow)
        self.assertIn("--print-base-images", workflow)
        self.assertIn('echo "tag=inputs-${fingerprint}"', workflow)
        self.assertIn('docker buildx imagetools create "${args[@]}" "$IMAGE:$INPUT_TAG"', workflow)
        self.assertIn("if: steps.reuse.outputs.reuse != 'true'", workflow)
        self.assertIn("cache-from: type=gha,scope=${{ matrix.image }}", workflow)
        self.assertIn("force_rebuild:", workflow)
        self.assertIn("pull: true", workflow)
        self.assertIn("no-cache: ${{ github.event.inputs.force_rebuild == 'true' }}", workflow)
        self.assertNotIn("done < <(python3 scripts/container_input_digest.py", workflow)

    def test_optional_smokes_skip_automated_sync_prs_only(self):
        skip = "if: ${{ !startsWith(github.head_ref, 'automation/sync-main-to-develop-') }}"
        for filename, jobs in (("desktop-platform-smoke.yml", 2), ("managed-native-runtime-smoke.yml", 1)):
            workflow = (ROOT / ".github" / "workflows" / filename).read_text(encoding="utf-8")
            with self.subTest(filename=filename):
                self.assertEqual(workflow.count(skip), jobs)
        for required in ("ci.yml", "secret-scan.yml"):
            workflow = (ROOT / ".github" / "workflows" / required).read_text(encoding="utf-8")
            self.assertNotIn("automation/sync-main-to-develop-", workflow)

    def test_sync_workflow_closes_only_superseded_sync_prs(self):
        workflow = (ROOT / ".github" / "workflows" / "sync-main-to-develop.yml").read_text(encoding="utf-8")

        self.assertIn("Close superseded sync PRs", workflow)
        self.assertIn('if [ "$head" != "$SYNC_BRANCH" ]; then', workflow)
        self.assertIn("automation/sync-main-to-develop-*)", workflow)
        self.assertIn("select(.isCrossRepository | not)", workflow)
        self.assertIn('|| echo "::warning::Could not close superseded sync PR #$number"', workflow)
        # Dispatch both protected checks before cleanup and leave merging to review.
        close_at = workflow.index("Close superseded sync PRs")
        self.assertGreater(close_at, workflow.index("gh workflow run secret-scan.yml"))
        self.assertGreater(close_at, workflow.index("gh workflow run ci.yml"))
        self.assertNotIn("gh pr merge", workflow)
        self.assertNotIn("--auto", workflow)

    def test_desktop_app_uses_package_metadata_for_browser_version_fallback(self):
        js = (ROOT / "apps" / "desktop-runner" / "src" / "main.js").read_text(encoding="utf-8")
        html = (ROOT / "apps" / "desktop-runner" / "src" / "desktopViews.js").read_text(encoding="utf-8")

        self.assertIn('import packageInfo from "../package.json"', js)
        self.assertIn("const APP_VERSION_FALLBACK = packageInfo.version;", js)
        self.assertNotIn('APP_VERSION_FALLBACK = "0.1.', js)
        self.assertIn("data-app-version", html)
        self.assertNotIn("data-app-version>0.1.", html)

    def test_sync_versions_updates_required_manifest_copies_from_version_file(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                root / "python/runner-core",
                root / "python/runner-core/src/infergrade",
                root / "apps/desktop-runner/src-tauri",
                root / "apps/runner-cli",
                root / "crates/runner-engine",
            ]
            for path in paths:
                path.mkdir(parents=True)
            (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")
            (root / "python/runner-core/pyproject.toml").write_text('version = "0.0.1"\n', encoding="utf-8")
            (root / "python/runner-core/setup.py").write_text('version="0.0.1",\n', encoding="utf-8")
            (root / "python/runner-core/src/infergrade/__init__.py").write_text(
                '__version__ = "0.0.1"\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/package.json").write_text(
                '{"name":"infergrade-desktop-runner","version":"0.0.1"}\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/package-lock.json").write_text(
                '{"name":"infergrade-desktop-runner","version":"0.0.1","packages":{"":{"version":"0.0.1"}}}\n',
                encoding="utf-8",
            )
            (root / "apps/desktop-runner/src-tauri/tauri.conf.json").write_text(
                '{"productName":"InferGrade Runner","version":"0.0.1"}\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/src-tauri/Cargo.toml").write_text(
                '[package]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "apps/runner-cli/Cargo.toml").write_text(
                '[package]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "crates/runner-engine/Cargo.toml").write_text(
                '[package]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "Cargo.lock").write_text(
                '[[package]]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n'
                '[[package]]\nname = "schannel"\nversion = "0.1.29"\n',
                encoding="utf-8",
            )

            changed = sync_versions(root)

            self.assertIn("python/runner-core/pyproject.toml", changed)
            self.assertIn('version = "1.2.3"', (root / "python/runner-core/pyproject.toml").read_text())
            self.assertIn('version="1.2.3"', (root / "python/runner-core/setup.py").read_text())
            self.assertIn('__version__ = "1.2.3"', (root / "python/runner-core/src/infergrade/__init__.py").read_text())
            self.assertEqual(
                "1.2.3",
                json.loads((root / "apps/desktop-runner/package.json").read_text(encoding="utf-8"))["version"],
            )
            self.assertEqual(
                "1.2.3",
                json.loads((root / "apps/desktop-runner/package-lock.json").read_text(encoding="utf-8"))["packages"][
                    ""
                ]["version"],
            )
            self.assertIn('version = "1.2.3"', (root / "apps/desktop-runner/src-tauri/Cargo.toml").read_text())
            self.assertIn('version = "1.2.3"', (root / "apps/runner-cli/Cargo.toml").read_text())
            self.assertIn('version = "1.2.3"', (root / "crates/runner-engine/Cargo.toml").read_text())
            workspace_cargo_lock = (root / "Cargo.lock").read_text()
            self.assertIn('name = "infergrade-runner-cli"\nversion = "1.2.3"', workspace_cargo_lock)
            self.assertIn('name = "infergrade_desktop_runner"\nversion = "1.2.3"', workspace_cargo_lock)
            self.assertIn('name = "infergrade_runner_engine"\nversion = "1.2.3"', workspace_cargo_lock)
            self.assertIn('name = "schannel"\nversion = "0.1.29"', workspace_cargo_lock)

    def test_sync_versions_fails_instead_of_rewriting_dependency_lock_versions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                root / "python/runner-core",
                root / "python/runner-core/src/infergrade",
                root / "apps/desktop-runner/src-tauri",
                root / "apps/runner-cli",
                root / "crates/runner-engine",
            ]
            for path in paths:
                path.mkdir(parents=True)
            (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")
            (root / "python/runner-core/pyproject.toml").write_text('version = "0.0.1"\n', encoding="utf-8")
            (root / "python/runner-core/setup.py").write_text('version="0.0.1",\n', encoding="utf-8")
            (root / "python/runner-core/src/infergrade/__init__.py").write_text(
                '__version__ = "0.0.1"\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/package.json").write_text(
                '{"name":"infergrade-desktop-runner","version":"0.0.1"}\n', encoding="utf-8"
            )
            lockfile = (
                '{"name":"infergrade-desktop-runner","version":"0.0.1","packages":{'
                '"node_modules/dependency":{"version":"9.9.9"}}}\n'
            )
            lock_path = root / "apps/desktop-runner/package-lock.json"
            lock_path.write_text(lockfile, encoding="utf-8")
            (root / "apps/desktop-runner/src-tauri/tauri.conf.json").write_text(
                '{"$schema":"https://schema.tauri.app/config/2","productName":"InferGrade Runner","version":"0.0.1"}\n',
                encoding="utf-8",
            )
            (root / "apps/desktop-runner/src-tauri/Cargo.toml").write_text(
                '[package]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "apps/runner-cli/Cargo.toml").write_text(
                '[package]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "crates/runner-engine/Cargo.toml").write_text(
                '[package]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "Cargo.lock").write_text(
                '[[package]]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "root package entry"):
                sync_versions(root)
            self.assertEqual(lockfile, lock_path.read_text(encoding="utf-8"))

    def test_sync_versions_dry_run_reports_changes_without_writing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = [
                root / "python/runner-core",
                root / "python/runner-core/src/infergrade",
                root / "apps/desktop-runner/src-tauri",
                root / "apps/runner-cli",
                root / "crates/runner-engine",
            ]
            for path in paths:
                path.mkdir(parents=True)
            (root / "VERSION").write_text("1.2.3\n", encoding="utf-8")
            (root / "python/runner-core/pyproject.toml").write_text('version = "0.0.1"\n', encoding="utf-8")
            (root / "python/runner-core/setup.py").write_text('version="0.0.1",\n', encoding="utf-8")
            (root / "python/runner-core/src/infergrade/__init__.py").write_text(
                '__version__ = "0.0.1"\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/package.json").write_text(
                '{"name":"infergrade-desktop-runner","version":"0.0.1"}\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/package-lock.json").write_text(
                '{"name":"infergrade-desktop-runner","version":"0.0.1","packages":{"":{"version":"0.0.1"}}}\n',
                encoding="utf-8",
            )
            (root / "apps/desktop-runner/src-tauri/tauri.conf.json").write_text(
                '{"productName":"InferGrade Runner","version":"0.0.1"}\n', encoding="utf-8"
            )
            (root / "apps/desktop-runner/src-tauri/Cargo.toml").write_text(
                '[package]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "apps/runner-cli/Cargo.toml").write_text(
                '[package]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "crates/runner-engine/Cargo.toml").write_text(
                '[package]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )
            (root / "Cargo.lock").write_text(
                '[[package]]\nname = "infergrade-runner-cli"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_desktop_runner"\nversion = "0.0.1"\n'
                '[[package]]\nname = "infergrade_runner_engine"\nversion = "0.0.1"\n',
                encoding="utf-8",
            )

            changed = sync_versions(root, dry_run=True)

            self.assertIn("python/runner-core/pyproject.toml", changed)
            self.assertIn('version = "0.0.1"', (root / "python/runner-core/pyproject.toml").read_text())

    def test_desktop_release_workflow_publishes_immutable_versioned_release_only_when_dispatched(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertIn("workflow_dispatch:", workflow)
        self.assertNotIn("  push:", workflow)
        self.assertIn("group: desktop-runner-release", workflow)
        self.assertIn("cancel-in-progress: false", workflow)
        self.assertIn('description: "SemVer desktop app version to publish; defaults to VERSION on main"', workflow)
        self.assertIn('default: ""', workflow)
        self.assertIn('desktop_version="$(cat VERSION)"', workflow)
        self.assertNotIn('default: "0.1.', workflow)
        self.assertIn('if [ "$GITHUB_REF" != "refs/heads/main" ]', workflow)
        self.assertIn('if [ "$DESKTOP_VERSION" != "$source_version" ]', workflow)
        self.assertIn('echo "release-tag=v$desktop_version"', workflow)
        self.assertIn("Verify immutable release tag", workflow)
        self.assertIn('if [ "$tag_commit" != "$GITHUB_SHA" ]', workflow)
        self.assertIn("./scripts/build_desktop_runner.sh --check-only", workflow)
        self.assertIn("./scripts/build_desktop_runner.sh --with-updater --skip-checks", workflow)
        self.assertIn("./scripts/verify_desktop_macos_release.sh", workflow)
        self.assertIn("target/release/bundle/dmg/*.dmg", workflow)
        self.assertIn("./scripts/notarize_desktop_dmg.sh", workflow)
        self.assertLess(
            workflow.index("./scripts/notarize_desktop_dmg.sh"),
            workflow.index("./scripts/verify_desktop_macos_release.sh"),
        )
        self.assertIn("./scripts/write_desktop_release_checksums.py", workflow)
        self.assertIn("target/release/public-macos/SHA256SUMS.macos", workflow)
        self.assertIn("prepare_desktop_release_dmg.py", workflow)
        self.assertIn("InferGrade.Runner.macOS-arm64.dmg", workflow)
        self.assertIn("gh release upload", workflow)
        self.assertIn("gh release download", workflow)
        self.assertIn("Create or resume versioned draft release", workflow)
        self.assertIn("--draft", workflow)
        self.assertIn("--verify-tag", workflow)
        self.assertIn("already published and immutable", workflow)
        self.assertIn("Reconcile desktop release asset set", workflow)
        self.assertIn("gh release delete-asset", workflow)
        self.assertIn("Verify draft desktop release", workflow)
        self.assertIn("Publish immutable versioned desktop release", workflow)
        self.assertIn('gh release edit "$RELEASE_TAG" --draft=false --latest', workflow)
        self.assertLess(workflow.index("Verify draft desktop release"), workflow.index("Publish immutable versioned desktop release"))
        self.assertNotIn("RELEASE_TAG: desktop-runner-latest", workflow)
        self.assertIn("published without GitHub release immutability", workflow)
        self.assertIn("--required-dmg-name \"$PUBLIC_DMG_NAME\"", workflow)
        self.assertIn("--reject-unexpected", workflow)
        self.assertIn("releases/latest/download/infergrade-runner-desktop-latest.json", workflow)
        self.assertIn("releases/latest/download/$asset_name", workflow)
        self.assertIn("curl --fail --location --silent --show-error --retry 5 --retry-all-errors --retry-delay 2", workflow)
        self.assertIn('test "$actual_sha" = "$expected_sha"', workflow)
        self.assertIn("needs: [release-metadata, macos-preview, macos-index-smoke, windows-package-smoke, linux-package-smoke, headless-package]", workflow)
        self.assertIn("merge-multiple: true", workflow)
        self.assertLess(workflow.index("Install and launch Windows packages"), workflow.index("Publish immutable versioned desktop release"))
        self.assertLess(workflow.index("Install and launch Linux packages"), workflow.index("Publish immutable versioned desktop release"))

    def test_signed_windows_release_cannot_accept_missing_or_preview_assets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            msi = root / "InferGrade.Runner.Windows-x64.msi"
            exe = root / "InferGrade.Runner.Windows-x64.exe"
            checksums = root / "SHA256SUMS"
            def check(assets):
                for artifact in assets:
                    artifact.write_bytes(b"fixture-not-an-authenticode-proof")
                with patch.object(sys, "argv", ["checksums", "--output", str(checksums), *map(str, assets)]):
                    write_desktop_release_checksums()
                with patch.object(sys, "argv", ["verify", "--directory", str(root), "--require-windows", "--reject-unexpected"]):
                    return verify_desktop_release_artifacts()
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "Required signed Windows"):
                    check([msi])
                self.assertEqual(check([msi, exe]), 0)
                preview = root / "InferGrade.Runner.Windows-x64-UNSIGNED-PREVIEW.exe"
                with self.assertRaisesRegex(SystemExit, "must not contain unsigned preview"):
                    check([msi, exe, preview])

    def test_desktop_release_dmg_gets_stable_url_safe_public_name(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "InferGrade Runner_0.3.37_aarch64.dmg"
            source.write_bytes(b"signed-notarized-dmg")

            destination = prepare_public_dmg(root)

            self.assertEqual(destination.name, DEFAULT_PUBLIC_DMG_NAME)
            self.assertEqual(destination.read_bytes(), b"signed-notarized-dmg")
            self.assertFalse(source.exists())

    def test_desktop_release_dmg_preparation_fails_closed_on_ambiguous_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "one.dmg").write_bytes(b"one")
            (root / "two.dmg").write_bytes(b"two")
            with self.assertRaisesRegex(ValueError, "exactly one DMG"):
                prepare_public_dmg(root)
            with self.assertRaisesRegex(ValueError, "plain .dmg filename"):
                prepare_public_dmg(root, "../installer.dmg")

    def test_desktop_release_workflow_smokes_windows_and_linux_packages(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertIn("permissions:\n  contents: read", workflow)
        self.assertIn("macos-preview:\n    name: Build signed macOS desktop package", workflow)
        self.assertIn("macos-preview:", workflow)
        self.assertIn("publish-release:\n    name: Publish verified cross-platform release", workflow)
        self.assertIn("windows-package-smoke:", workflow)
        self.assertIn("linux-package-smoke:", workflow)
        self.assertIn("runs-on: windows-latest", workflow)
        self.assertIn("runs-on: ubuntu-22.04", workflow)
        self.assertIn("windows-package-smoke:\n    name: Build and smoke Windows desktop packages", workflow)
        self.assertIn("linux-package-smoke:\n    name: Build and smoke Linux desktop packages", workflow)
        self.assertIn("tauri build --bundles 'nsis,msi' --config $configPath", workflow)
        self.assertIn("npm run build:linux", workflow)
        self.assertIn("libwebkit2gtk-4.1-dev", workflow)
        self.assertIn("libayatana-appindicator3-dev", workflow)
        self.assertIn("actions/upload-artifact@", workflow)
        self.assertEqual(workflow.count("retention-days: 7"), 4)
        self.assertIn("infergrade-runner-desktop-windows-${{ github.sha }}", workflow)
        self.assertIn("infergrade-runner-desktop-linux-${{ github.sha }}", workflow)
        self.assertIn("smoke_desktop_windows_packages.ps1", workflow)
        self.assertIn("smoke_desktop_linux_packages.sh", workflow)
        self.assertIn("InferGrade.Runner.Windows-x64.exe", workflow)
        self.assertIn("InferGrade.Runner.Windows-x64.msi", workflow)
        self.assertIn("InferGrade.Runner.Linux-x86_64.deb", workflow)
        self.assertIn("InferGrade.Runner.Linux-x86_64.AppImage", workflow)
        self.assertIn("target/release/bundle/deb/*.deb", workflow)
        self.assertIn("target/release/bundle/appimage/*.AppImage", workflow)
        self.assertNotIn("target/release/bundle/rpm/*", workflow)

    def test_desktop_package_smokes_upload_checksums_with_artifacts(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertEqual(workflow.count("./scripts/write_desktop_release_checksums.py"), 3)
        self.assertIn("target/release/public-windows/SHA256SUMS.windows", workflow)
        self.assertIn("$checksumInputs = @(", workflow)
        self.assertNotIn("target/release/public-windows/*.msi `", workflow)
        self.assertNotIn("target/release/public-windows/*.exe", workflow)
        self.assertIn("target/release/public-linux/SHA256SUMS.linux", workflow)
        self.assertIn("release-assets/SHA256SUMS", workflow)

    def test_desktop_platform_smoke_runs_only_for_relevant_pr_changes(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-platform-smoke.yml").read_text(encoding="utf-8")

        self.assertIn("pull_request:", workflow)
        self.assertIn('      - "apps/desktop-runner/**"', workflow)
        self.assertIn("Windows install and launch smoke", workflow)
        self.assertIn("Linux install and launch smoke", workflow)
        self.assertIn("smoke_desktop_windows_packages.ps1", workflow)
        self.assertIn("smoke_desktop_linux_packages.sh", workflow)
        self.assertIn("infergrade-runner-windows-candidate-${{ github.sha }}-${{ github.run_attempt }}", workflow)
        self.assertIn("infergrade-runner-linux-candidate-${{ github.sha }}-${{ github.run_attempt }}", workflow)
        self.assertIn("InferGrade.Runner.Windows-x64-UNSIGNED-PREVIEW.msi", workflow)
        self.assertIn("InferGrade.Runner.Windows-x64-UNSIGNED-PREVIEW.exe", workflow)
        self.assertIn("InferGrade.Runner.Linux-x86_64.deb", workflow)
        self.assertIn("InferGrade.Runner.Linux-x86_64.AppImage", workflow)
        self.assertEqual(workflow.count("CI-CANDIDATE-NOT-A-RELEASE.txt"), 4)
        self.assertIn("The Windows installers are unsigned and GPU execution was not tested.", workflow)
        self.assertIn("GPU execution was not tested.", workflow)
        self.assertEqual(workflow.count("--output target/release/public-"), 2)
        self.assertEqual(workflow.count("--reject-unexpected"), 2)
        self.assertEqual(workflow.count("retention-days: 7"), 2)
        self.assertNotIn("pull_request_target", workflow)

    def test_desktop_release_attests_and_reverifies_public_assets(self):
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertIn("id-token: write", workflow)
        self.assertIn("attestations: write", workflow)
        self.assertIn("artifact-metadata: write", workflow)
        self.assertRegex(workflow, r"actions/attest@[0-9a-f]{40} # v4\.\d+\.\d+")
        self.assertIn("subject-path: release-assets/*", workflow)
        self.assertIn("gh attestation verify", workflow)
        self.assertIn("--bundle \"$ATTESTATION_BUNDLE\"", workflow)
        self.assertIn("--signer-workflow \"${{ github.repository }}/.github/workflows/desktop-runner-release.yml\"", workflow)
        self.assertIn("--source-ref refs/heads/main", workflow)
        self.assertIn("--deny-self-hosted-runners", workflow)
        self.assertIn("verify_public_attestation", workflow)
        self.assertIn("gh release download \"$RELEASE_TAG\" --dir \"$published_dir\"", workflow)
        self.assertIn("Sigstore-backed GitHub build provenance", workflow)
        self.assertEqual(workflow.count("overwrite: true"), 5)
        self.assertLess(workflow.index("Assemble exact public asset set"), workflow.index("Attest exact public release assets"))
        self.assertLess(workflow.index("Attest exact public release assets"), workflow.index("Create or resume versioned draft release"))

    def test_desktop_package_smoke_scripts_preserve_gpu_proof_boundary(self):
        windows = (ROOT / "scripts" / "smoke_desktop_windows_packages.ps1").read_text(encoding="utf-8")
        linux = (ROOT / "scripts" / "smoke_desktop_linux_packages.sh").read_text(encoding="utf-8")

        self.assertIn("desktop-self-test", windows)
        self.assertIn("Assert-DesktopLaunch", windows)
        self.assertEqual(windows.count("--check-packaged-ca"), 2)
        self.assertEqual(linux.count("--check-packaged-ca"), 2)
        self.assertIn("desktop_windows_gpu_execution=not_tested", windows)
        self.assertIn("desktop-self-test", linux)
        self.assertIn("xvfb-run", linux)
        self.assertIn("desktop_linux_gpu_execution=not_tested", linux)

    def test_signed_runtime_catalog_bytes_are_not_rewritten_by_platform_checkouts(self):
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")

        self.assertIn("runtime/catalog/signed/*.json -text", attributes)
        self.assertIn("runtime/catalog/roots/*.json -text", attributes)

    def test_local_desktop_dmg_smoke_script_records_release_evidence(self):
        script = (ROOT / "scripts" / "smoke_desktop_dmg.sh").read_text(encoding="utf-8")

        self.assertIn("hdiutil attach", script)
        self.assertIn("codesign --verify --deep --strict --verbose=2", script)
        self.assertIn("env -i HOME=\"$HOME\" PATH='/usr/bin:/bin'", script)
        self.assertIn("infergrade-sidecar", script)
        self.assertIn("infergrade_desktop_runner", script)
        self.assertIn("desktop_dmg_smoke=pass", script)
        self.assertIn("desktop_dmg_sha256=", script)
        self.assertIn("desktop_dmg_sidecar_version=", script)
        self.assertIn("desktop_dmg_notarization=not_checked_by_local_smoke", script)
        self.assertIn("does not\nreplace Developer ID signing", script)

    def test_desktop_release_docs_match_protected_signing_and_notarization_gate(self):
        docs = (ROOT / "docs" / "contributing" / "releasing.md").read_text(encoding="utf-8")
        workflow = (ROOT / ".github" / "workflows" / "desktop-runner-release.yml").read_text(encoding="utf-8")

        self.assertIn("Verify signing and notarization inputs", workflow)
        self.assertIn("TAURI_SIGNING_PRIVATE_KEY", workflow)
        self.assertIn("TAURI_SIGNING_PRIVATE_KEY_PASSWORD", workflow)
        self.assertIn("APPLE_CERTIFICATE", workflow)
        self.assertIn("APPLE_CERTIFICATE_PASSWORD", workflow)
        self.assertIn("APPLE_ID", workflow)
        self.assertIn("APPLE_PASSWORD", workflow)
        self.assertIn("APPLE_API_KEY", workflow)
        self.assertIn("APPLE_API_ISSUER", workflow)
        self.assertIn("APPLE_API_PRIVATE_KEY", workflow)
        self.assertIn("APPLE_API_KEY_PATH", workflow)
        self.assertNotIn("secrets.APPLE_SIGNING_IDENTITY", workflow)
        self.assertIn("APPLE_TEAM_ID", workflow)
        self.assertIn('security find-identity -v -p codesigning "$keychain_path"', workflow)
        self.assertIn("INFERGRADE_MACOS_CODESIGN_IDENTITY=$codesign_identity", workflow)
        self.assertIn("INFERGRADE_MACOS_SIGNING_IDENTITY=$signing_identity", workflow)
        self.assertIn('"Developer ID Application:', workflow)
        self.assertIn("Missing desktop release signing/notarization input(s)", workflow)
        self.assertIn('identity_count" -ne 1', workflow)
        self.assertIn("Check desktop app dependencies", workflow)
        self.assertIn("Verify matching public runtime and capability images", workflow)
        self.assertIn('INFERGRADE_IMAGE_TAG="$DESKTOP_VERSION" ./scripts/verify_release_images.sh', workflow)
        self.assertIn('if [ "$DESKTOP_VERSION" != "$source_version" ]', workflow)
        self.assertIn("Validate Apple signing certificate password", workflow)
        self.assertIn("infergrade-release-certificate.p12", workflow)
        self.assertIn("openssl pkcs12", workflow)
        self.assertIn("-passin env:APPLE_CERTIFICATE_PASSWORD", workflow)
        self.assertIn("openssl pkcs12 -legacy", workflow)
        self.assertNotIn("-passin \"pass:$APPLE_CERTIFICATE_PASSWORD\"", workflow)
        self.assertIn("APPLE_CERTIFICATE could not be opened with APPLE_CERTIFICATE_PASSWORD", workflow)
        self.assertIn("Prepare App Store Connect API key", workflow)
        self.assertIn('if [ "$APPLE_NOTARIZATION_MODE" != "api_key" ]', workflow)
        self.assertIn('key_path="$RUNNER_TEMP/AuthKey_${APPLE_API_KEY}.p8"', workflow)
        self.assertIn("APPLE_NOTARIZATION_MODE=api_key", workflow)
        self.assertIn("APPLE_NOTARIZATION_MODE=apple_id", workflow)
        self.assertIn("must not fall back to ad-hoc signing or skip notarization", workflow)
        self.assertGreaterEqual(workflow.count("exit 1"), 2)
        self.assertIn("must not fall back to ad-hoc macOS signing or skip notarization", docs)
        self.assertIn("App Store Connect API-key credentials", docs)
        self.assertIn("Gatekeeper assessment", docs)
        self.assertIn("Local developer builds can still use ad-hoc signing", docs)
        self.assertIn("Recover A Certificate Secret Failure", docs)
        self.assertIn("Validate Apple signing certificate password", docs)
        self.assertIn("fix the certificate and password as a pair", docs)
        self.assertIn("openssl pkcs12 -in ~/Desktop/infergrade-developer-id-application.p12", docs)
        self.assertIn("base64 -i ~/Desktop/infergrade-developer-id-application.p12 | tr -d '\\n'", docs)
        self.assertIn("update the certificate and password secrets together", docs)
        self.assertIn("does not fall back to older capability images", docs)
        distribution_docs = (ROOT / "docs" / "contributing" / "desktop-distribution.md").read_text(encoding="utf-8")
        app_readme = (ROOT / "apps" / "desktop-runner" / "README.md").read_text(encoding="utf-8")
        self.assertIn("could not be opened with `APPLE_CERTIFICATE_PASSWORD`", app_readme)
        self.assertIn("verify it locally with `openssl pkcs12 -passin env:APPLE_CERTIFICATE_PASSWORD`", app_readme)
        for release_doc in (docs, distribution_docs, app_readme):
            self.assertIn("damaged and can't be opened", release_doc)
            self.assertIn("Do not ask users to bypass Gatekeeper", release_doc)
        self.assertNotIn("falls back to ad-hoc macOS signing only when Apple Developer ID credentials are absent", docs)
        self.assertNotIn("No Apple notarization credential was provided", workflow)

    def test_desktop_release_verification_checks_gatekeeper_and_stapled_tickets(self):
        script = (ROOT / "scripts" / "verify_desktop_macos_release.sh").read_text(encoding="utf-8")

        self.assertIn('if [ "$(uname -s)" != "Darwin" ]', script)
        self.assertIn("codesign --verify --deep --strict --verbose=2", script)
        self.assertIn("spctl --assess --type execute --verbose=4", script)
        self.assertIn("spctl --assess --type open --context context:primary-signature --verbose=4", script)
        self.assertEqual(script.count("xcrun stapler validate"), 2)
        self.assertIn("Expected exactly one macOS app bundle", script)
        self.assertIn("Expected exactly one macOS DMG", script)

    def test_desktop_dmg_notarization_script_submits_and_staples_dmg(self):
        script_path = ROOT / "scripts" / "notarize_desktop_dmg.sh"

        self.assertTrue(script_path.exists())
        script = script_path.read_text(encoding="utf-8")
        self.assertIn('if [ "$(uname -s)" != "Darwin" ]', script)
        self.assertIn("Expected exactly one macOS DMG", script)
        self.assertIn("xcrun notarytool submit", script)
        self.assertIn("--wait", script)
        self.assertIn("--key \"$APPLE_API_KEY_PATH\"", script)
        self.assertIn("--key-id \"$APPLE_API_KEY\"", script)
        self.assertIn("--issuer \"$APPLE_API_ISSUER\"", script)
        self.assertIn("--apple-id \"$APPLE_ID\"", script)
        self.assertIn("--password \"$APPLE_PASSWORD\"", script)
        self.assertIn("--team-id \"$APPLE_TEAM_ID\"", script)
        self.assertIn("xcrun stapler staple \"$dmg\"", script)

    def test_desktop_build_script_ignores_empty_apple_signing_env(self):
        script = (ROOT / "scripts" / "build_desktop_runner.sh").read_text(encoding="utf-8")

        self.assertIn("unset_if_empty APPLE_CERTIFICATE", script)
        self.assertIn("unset_if_empty APPLE_CERTIFICATE_PASSWORD", script)
        self.assertIn("unset_if_empty APPLE_ID", script)
        self.assertIn("unset APPLE_ID", script)
        self.assertIn("unset APPLE_PASSWORD", script)
        self.assertIn("--check-only", script)
        self.assertIn("--skip-checks", script)
        self.assertIn('MACOS_SIGNING_IDENTITY="-"', script)

    def test_desktop_build_generates_platform_sidecar_from_source(self):
        build_script = (ROOT / "scripts" / "build_desktop_runner.sh").read_text(encoding="utf-8")
        sidecar_script_path = ROOT / "scripts" / "build_desktop_sidecar.sh"
        sidecar_manifest_path = ROOT / "apps" / "desktop-runner" / "sidecar" / "Cargo.toml"
        sidecar_source_path = ROOT / "apps" / "desktop-runner" / "sidecar" / "src" / "main.rs"
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")

        self.assertTrue(sidecar_script_path.exists())
        sidecar_script = sidecar_script_path.read_text(encoding="utf-8")
        self.assertTrue(sidecar_manifest_path.exists())
        self.assertTrue(sidecar_source_path.exists())
        self.assertIn("build_desktop_sidecar.sh", build_script)
        self.assertIn("rustc -Vv", sidecar_script)
        self.assertIn("host:", sidecar_script)
        self.assertIn("infergrade-sidecar-${TARGET_TRIPLE}${EXE_SUFFIX}", sidecar_script)
        self.assertIn("x86_64-pc-windows-msvc", sidecar_script)
        self.assertIn("apps/desktop-runner/src-tauri/binaries/infergrade-sidecar-*", gitignore)

    def test_desktop_release_checksums_manifest_is_deterministic(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dmg = root / "InferGrade Runner_0.1.13_aarch64.dmg"
            archive = root / "InferGrade.Runner.app.tar.gz"
            signature = root / "InferGrade.Runner.app.tar.gz.sig"
            manifest = root / "infergrade-runner-desktop-latest.json"
            output = root / "SHA256SUMS"
            dmg.write_bytes(b"dmg")
            archive.write_bytes(b"archive")
            signature.write_bytes(b"signature")
            manifest.write_text('{"version":"0.1.13"}\n', encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(output),
                    str(signature),
                    str(dmg),
                    str(manifest),
                    str(archive),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_release_checksums(), 0)
            finally:
                sys.argv = old_argv

            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                [line.split("  ", 1)[1] for line in lines],
                [
                    "InferGrade Runner_0.1.13_aarch64.dmg",
                    "InferGrade.Runner.app.tar.gz",
                    "InferGrade.Runner.app.tar.gz.sig",
                    "infergrade-runner-desktop-latest.json",
                ],
            )
            self.assertTrue(all(len(line.split("  ", 1)[0]) == 64 for line in lines))

    def test_desktop_release_checksums_ignore_packager_staging_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            deb = root / "InferGrade Runner_0.1.30_amd64.deb"
            appimage = root / "InferGrade Runner_0.1.30_amd64.AppImage"
            deb_staging = root / "InferGrade Runner_0.1.30_amd64"
            appimage_staging = root / "InferGrade Runner.AppDir"
            output = root / "SHA256SUMS"
            deb.write_bytes(b"deb")
            appimage.write_bytes(b"appimage")
            deb_staging.mkdir()
            appimage_staging.mkdir()

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(output),
                    str(deb_staging),
                    str(appimage_staging),
                    str(deb),
                    str(appimage),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_release_checksums(), 0)
            finally:
                sys.argv = old_argv

            names = [line.split("  ", 1)[1] for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(names, [appimage.name, deb.name])

    def test_desktop_release_checksums_fails_when_only_directories_are_provided(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            staging = root / "InferGrade Runner.AppDir"
            staging.mkdir()
            output = root / "SHA256SUMS"

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(output),
                    str(staging),
                ]
                with self.assertRaises(SystemExit) as raised:
                    write_desktop_release_checksums()
            finally:
                sys.argv = old_argv

            self.assertIn("No release artifacts", str(raised.exception))
            self.assertFalse(output.exists())

    def test_desktop_release_checksums_fails_for_missing_artifacts(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "SHA256SUMS"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(output),
                    str(Path(tmp) / "missing.dmg"),
                ]
                with self.assertRaises(SystemExit) as raised:
                    write_desktop_release_checksums()
            finally:
                sys.argv = old_argv

            self.assertIn("Missing release artifact", str(raised.exception))
            self.assertFalse(output.exists())

    def test_desktop_release_artifact_verifier_checks_checksums_and_updater_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dmg = root / DEFAULT_PUBLIC_DMG_NAME
            archive = root / "InferGrade Runner.app.tar.gz"
            signature = root / "InferGrade Runner.app.tar.gz.sig"
            manifest = root / "infergrade-runner-desktop-latest.json"
            checksums = root / "SHA256SUMS"
            dmg.write_bytes(b"dmg")
            archive.write_bytes(b"archive")
            signature.write_text("trusted-signature\n", encoding="utf-8")
            manifest.write_text(
                json.dumps(
                    {
                        "version": "0.2.5",
                        "platforms": {
                            "darwin-aarch64": {
                                "signature": "trusted-signature",
                                "url": "https://example.test/releases/InferGrade%20Runner.app.tar.gz",
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(checksums),
                    str(dmg),
                    str(archive),
                    str(signature),
                    str(manifest),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_release_checksums(), 0)
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-dmg",
                    "--required-dmg-name",
                    DEFAULT_PUBLIC_DMG_NAME,
                    "--require-updater",
                    "--reject-unexpected",
                ]
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(verify_desktop_release_artifacts(), 0)
            finally:
                sys.argv = old_argv

            output = stdout.getvalue()
            self.assertIn("desktop_release_artifacts_verified=4", output)
            self.assertIn("desktop_release_notarization=not_checked_by_artifact_manifest", output)

            stale_dmg = root / "InferGrade.Runner_0.3.36_aarch64.dmg"
            stale_dmg.write_bytes(b"stale")
            old_argv = sys.argv
            try:
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--required-dmg-name",
                    DEFAULT_PUBLIC_DMG_NAME,
                    "--require-updater",
                    "--reject-unexpected",
                ]
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
            finally:
                sys.argv = old_argv
            self.assertIn("exactly one DMG", str(raised.exception))

    def test_desktop_release_artifact_verifier_requires_named_cross_platform_assets(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = [
                root / "InferGrade.Runner.Linux-x86_64.deb",
                root / "InferGrade.Runner.Linux-x86_64.AppImage",
                root / "InferGrade.Runner.Windows-x64-UNSIGNED-PREVIEW.msi",
                root / "InferGrade.Runner.Windows-x64-UNSIGNED-PREVIEW.exe",
            ]
            for index, artifact in enumerate(assets):
                artifact.write_bytes(f"artifact-{index}".encode())
            checksums = root / "SHA256SUMS"

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_release_checksums",
                    "--output",
                    str(checksums),
                    *(str(artifact) for artifact in assets),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_release_checksums(), 0)
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-linux",
                    "--require-windows-preview",
                    "--reject-unexpected",
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(verify_desktop_release_artifacts(), 0)

                assets[0].unlink()
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-linux",
                ]
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
                self.assertIn("Missing checksummed artifact", str(raised.exception))
            finally:
                sys.argv = old_argv

    def test_release_verifier_requires_installer_and_exact_headless_version(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = [root / 'install.sh', root / 'infergrade-runner-0.3.65-linux-x86_64.tar.gz']
            for artifact in assets:
                artifact.write_bytes(b'checksummed release fixture')
            with patch.object(sys, 'argv', ['checksums', '--output', str(root / 'SHA256SUMS'), *(str(item) for item in assets)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    write_desktop_release_checksums()
            for version, succeeds in [('0.3.65', True), ('0.3.64', False)]:
                args = ['verify', '--directory', str(root), '--required-headless-version', version, '--reject-unexpected']
                with patch.object(sys, 'argv', args):
                    if succeeds:
                        with contextlib.redirect_stdout(io.StringIO()):
                            self.assertEqual(verify_desktop_release_artifacts(), 0)
                    else:
                        with self.assertRaisesRegex(SystemExit, 'Required headless release asset'):
                            verify_desktop_release_artifacts()

    def test_desktop_release_artifact_verifier_rejects_bad_checksums_and_missing_signatures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dmg = root / "InferGrade Runner_0.2.5_aarch64.dmg"
            archive = root / "InferGrade Runner.app.tar.gz"
            manifest = root / "infergrade-runner-desktop-latest.json"
            checksums = root / "SHA256SUMS"
            dmg.write_bytes(b"dmg")
            archive.write_bytes(b"archive")
            manifest.write_text(
                json.dumps(
                    {
                        "version": "0.2.5",
                        "platforms": {
                            "darwin-aarch64": {
                                "signature": "trusted-signature",
                                "url": "https://example.test/releases/InferGrade%20Runner.app.tar.gz",
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            checksums.write_text("%s  %s\n" % ("0" * 64, dmg.name), encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-dmg",
                ]
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
                self.assertIn("Checksum mismatch", str(raised.exception))

                checksums.write_text(
                    "%s  %s\n%s  %s\n%s  %s\n"
                    % (
                        __import__("hashlib").sha256(dmg.read_bytes()).hexdigest(),
                        dmg.name,
                        __import__("hashlib").sha256(archive.read_bytes()).hexdigest(),
                        archive.name,
                        __import__("hashlib").sha256(manifest.read_bytes()).hexdigest(),
                        manifest.name,
                    ),
                    encoding="utf-8",
                )
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-updater",
                ]
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
                self.assertIn("Updater signature artifact is missing", str(raised.exception))
            finally:
                sys.argv = old_argv

    def test_desktop_release_artifact_verifier_rejects_signature_mismatch_and_unchecksummed_updater_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dmg = root / "InferGrade Runner_0.2.5_aarch64.dmg"
            archive = root / "InferGrade Runner.app.tar.gz"
            signature = root / "InferGrade Runner.app.tar.gz.sig"
            manifest = root / "infergrade-runner-desktop-latest.json"
            checksums = root / "SHA256SUMS"
            dmg.write_bytes(b"dmg")
            archive.write_bytes(b"archive")
            signature.write_text("actual-signature\n", encoding="utf-8")
            manifest.write_text(
                json.dumps(
                    {
                        "version": "0.2.5",
                        "platforms": {
                            "darwin-aarch64": {
                                "signature": "manifest-signature",
                                "url": "https://example.test/releases/InferGrade%20Runner.app.tar.gz",
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            old_argv = sys.argv
            try:
                checksums.write_text(
                    "%s  %s\n%s  %s\n%s  %s\n%s  %s\n"
                    % (
                        __import__("hashlib").sha256(dmg.read_bytes()).hexdigest(),
                        dmg.name,
                        __import__("hashlib").sha256(archive.read_bytes()).hexdigest(),
                        archive.name,
                        __import__("hashlib").sha256(signature.read_bytes()).hexdigest(),
                        signature.name,
                        __import__("hashlib").sha256(manifest.read_bytes()).hexdigest(),
                        manifest.name,
                    ),
                    encoding="utf-8",
                )
                sys.argv = [
                    "verify_desktop_release_artifacts",
                    "--directory",
                    str(root),
                    "--require-updater",
                ]
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
                self.assertIn("signature does not match", str(raised.exception))

                manifest.write_text(
                    json.dumps(
                        {
                            "version": "0.2.5",
                            "platforms": {
                                "darwin-aarch64": {
                                    "signature": "actual-signature",
                                    "url": "https://example.test/releases/InferGrade%20Runner.app.tar.gz",
                                }
                            },
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                checksums.write_text(
                    "%s  %s\n%s  %s\n"
                    % (
                        __import__("hashlib").sha256(dmg.read_bytes()).hexdigest(),
                        dmg.name,
                        __import__("hashlib").sha256(manifest.read_bytes()).hexdigest(),
                        manifest.name,
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(SystemExit) as raised:
                    verify_desktop_release_artifacts()
                self.assertIn("not covered by SHA256SUMS", str(raised.exception))
            finally:
                sys.argv = old_argv

    def test_desktop_update_manifest_quotes_archive_url_and_preserves_metadata(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle_dir = root / "bundle"
            bundle_dir.mkdir()
            archive = bundle_dir / "InferGrade Runner.app.tar.gz"
            signature = bundle_dir / "InferGrade Runner.app.tar.gz.sig"
            output = root / "latest.json"
            archive.write_bytes(b"archive")
            signature.write_text("trusted-signature\n", encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_update_manifest",
                    "--bundle-dir",
                    str(bundle_dir),
                    "--version",
                    "0.1.13",
                    "--base-url",
                    "https://example.test/releases/",
                    "--notes",
                    "Desktop update notes.",
                    "--platform",
                    "darwin-aarch64",
                    "--output",
                    str(output),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_update_manifest(), 0)
            finally:
                sys.argv = old_argv

            manifest = __import__("json").loads(output.read_text(encoding="utf-8"))
            platform = manifest["platforms"]["darwin-aarch64"]
            self.assertEqual("0.1.13", manifest["version"])
            self.assertEqual("Desktop update notes.", manifest["notes"])
            self.assertEqual("trusted-signature", platform["signature"])
            self.assertEqual("https://example.test/releases/InferGrade%20Runner.app.tar.gz", platform["url"])
            self.assertRegex(manifest["pub_date"], r"Z$")

    def test_desktop_update_manifest_can_include_multiple_platform_artifacts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mac_archive = root / "InferGrade Runner.app.tar.gz"
            mac_signature = root / "InferGrade Runner.app.tar.gz.sig"
            windows_archive = root / "InferGrade Runner_0.1.13_x64-setup.exe.zip"
            windows_signature = root / "InferGrade Runner_0.1.13_x64-setup.exe.zip.sig"
            output = root / "latest.json"
            mac_archive.write_bytes(b"mac archive")
            mac_signature.write_text("mac-signature\n", encoding="utf-8")
            windows_archive.write_bytes(b"windows archive")
            windows_signature.write_text("windows-signature\n", encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_update_manifest",
                    "--version",
                    "0.1.13",
                    "--base-url",
                    "https://example.test/releases",
                    "--notes",
                    "Desktop update notes.",
                    "--artifact",
                    f"darwin-aarch64={mac_archive}",
                    "--artifact",
                    f"windows-x86_64={windows_archive}",
                    "--output",
                    str(output),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(write_desktop_update_manifest(), 0)
            finally:
                sys.argv = old_argv

            manifest = __import__("json").loads(output.read_text(encoding="utf-8"))
            self.assertEqual(
                sorted(manifest["platforms"].keys()),
                ["darwin-aarch64", "windows-x86_64"],
            )
            self.assertEqual("mac-signature", manifest["platforms"]["darwin-aarch64"]["signature"])
            self.assertEqual("windows-signature", manifest["platforms"]["windows-x86_64"]["signature"])
            self.assertEqual(
                "https://example.test/releases/InferGrade%20Runner_0.1.13_x64-setup.exe.zip",
                manifest["platforms"]["windows-x86_64"]["url"],
            )

    def test_updater_publication_requires_all_shipped_platforms(self):
        from scripts.verify_desktop_release_artifacts import verify_update_manifest
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "latest.json"
            manifest.write_text(json.dumps({"version": "0.3.62", "platforms": {
                "darwin-aarch64": {"url": "https://example.test/mac.tar.gz", "signature": "sig"}
            }}))
            with self.assertRaisesRegex(SystemExit, "missing required platform.*linux-x86_64.*windows-x86_64"):
                verify_update_manifest(root, manifest, True, {manifest.name}, ["linux-x86_64", "windows-x86_64"])

    def test_updater_release_signs_final_linux_bytes_and_preserves_windows_installer_type(self):
        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        self.assertLess(workflow.index("npm run build:linux"), workflow.index('tauri signer sign "${appimage[0]}"'))
        self.assertIn("windows-x86_64-msi=release-assets/InferGrade.Runner.Windows-x64.msi", workflow)
        self.assertIn("windows-x86_64-nsis=release-assets/InferGrade.Runner.Windows-x64.exe", workflow)
        self.assertIn("linux-x86_64=release-assets/InferGrade.Runner.Linux-x86_64.AppImage", workflow)
        self.assertIn("createUpdaterArtifacts -NotePropertyValue $true", workflow)

    def test_windows_release_rewrites_script_argument_without_losing_path_parameter(self):
        import re

        config = json.loads((ROOT / "apps/desktop-runner/src-tauri/tauri.azure-signing.conf.json").read_text())
        arguments = config["bundle"]["windows"]["signCommand"]["args"]
        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        hook_assignment = re.search(
            r"\$config\.bundle\.windows\.signCommand\.args\[(\d+)\] = "
            r"\(Resolve-Path ../../scripts/sign_desktop_windows\.ps1\)\.Path",
            workflow,
        )
        self.assertIsNotNone(hook_assignment)
        script_index = int(hook_assignment.group(1))
        self.assertEqual(script_index, arguments.index("-File") + 1)
        arguments[script_index] = "C:/checkout/scripts/sign_desktop_windows.ps1"
        self.assertEqual(arguments[arguments.index("-File") + 1], "C:/checkout/scripts/sign_desktop_windows.ps1")
        self.assertEqual(arguments[arguments.index("-Path") + 1], "%1")

    def test_windows_release_passes_bundle_list_as_one_literal_powershell_argument(self):
        import re

        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        command = next(line for line in workflow.splitlines() if "tauri build --bundles" in line)
        bundle_argument = re.search(r"--bundles\s+(['\"])([^'\"]+)\1\s+--config", command)
        self.assertIsNotNone(bundle_argument, "PowerShell comma-separated bundle lists must be quoted")
        self.assertEqual(bundle_argument.group(2).split(","), ["nsis", "msi"])
        self.assertIn("--verbose", command, "Tauri must expose custom signing child stderr on failure")

    @unittest.skipIf(sys.platform == "win32", "Release asset assembly runs on Linux")
    def test_release_checksum_assembly_normalizes_windows_names_before_reconciliation(self):
        workflow = (ROOT / ".github/workflows/desktop-runner-release.yml").read_text()
        assembly = next(line for line in workflow.splitlines() if 'cat "${checksum_parts[@]}"' in line)
        pipeline = assembly.split("|", 1)[1].rsplit(">", 1)[0].strip()
        digest = "a" * 64
        windows_names = ["InferGrade.Runner.Windows-x64.exe", "InferGrade.Runner.Windows-x64.exe.sig",
                         "InferGrade.Runner.Windows-x64.msi", "InferGrade.Runner.Windows-x64.msi.sig"]
        source = digest + "  InferGrade.Runner.app.tar.gz\n"
        source += "".join(digest + "  " + name + "\r\n" for name in windows_names)
        source += digest + "  infergrade-runner-desktop-latest.json\r\n"
        result = subprocess.run(["bash", "-o", "pipefail", "-c", pipeline], input=source,
                                text=True, capture_output=True, check=True)
        self.assertNotIn("\r", result.stdout)
        expected_names = {line.split("  ", 1)[1] for line in result.stdout.splitlines()}
        self.assertEqual(expected_names, set(windows_names + ["InferGrade.Runner.app.tar.gz"]))

    def test_desktop_update_manifest_requires_exactly_one_archive(self):
        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            bundle_dir.mkdir()
            output = Path(tmp) / "latest.json"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_update_manifest",
                    "--bundle-dir",
                    str(bundle_dir),
                    "--version",
                    "0.1.13",
                    "--base-url",
                    "https://example.test/releases",
                    "--output",
                    str(output),
                ]
                with self.assertRaises(SystemExit) as raised:
                    write_desktop_update_manifest()
            finally:
                sys.argv = old_argv

            self.assertIn("Expected exactly one updater .tar.gz archive", str(raised.exception))
            self.assertFalse(output.exists())

    def test_desktop_update_manifest_requires_signature(self):
        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            bundle_dir.mkdir()
            (bundle_dir / "InferGrade.Runner.app.tar.gz").write_bytes(b"archive")
            output = Path(tmp) / "latest.json"
            old_argv = sys.argv
            try:
                sys.argv = [
                    "write_desktop_update_manifest",
                    "--bundle-dir",
                    str(bundle_dir),
                    "--version",
                    "0.1.13",
                    "--base-url",
                    "https://example.test/releases",
                    "--output",
                    str(output),
                ]
                with self.assertRaises(SystemExit) as raised:
                    write_desktop_update_manifest()
            finally:
                sys.argv = old_argv

            self.assertIn("No signature file found", str(raised.exception))
            self.assertFalse(output.exists())

    def _on_the_day_of_the_python_pin(self):
        """The real check compares the pin with the calendar. These tests must not start to fail by it."""
        release = json.loads((ROOT / "runtime/desktop_python_runtime.json").read_text(encoding="utf-8"))["release"]
        pinned = date(int(release[:4]), int(release[4:6]), int(release[6:]))
        return patch("scripts.check_public_release_readiness._today", return_value=pinned)

    def test_public_release_readiness_fails_for_an_old_desktop_python(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "runtime/desktop_python_runtime.json"
            manifest.parent.mkdir()
            pinned = date(2026, 1, 31)
            manifest.write_text(json.dumps({"release": "20260131"}), encoding="utf-8")
            last = pinned + timedelta(days=MAX_DESKTOP_PYTHON_AGE_DAYS)
            self.assertEqual("pass", check_desktop_python_age(root, pinned).status)
            self.assertEqual("pass", check_desktop_python_age(root, last).status)
            old = check_desktop_python_age(root, last + timedelta(days=1))
            self.assertEqual("fail", old.status)
            self.assertIn("trusted certificate authorities", old.detail)
            self.assertEqual("fail", check_desktop_python_age(root, pinned - timedelta(days=1)).status)
            for text in ('{"release": "latest"}', '{"release": 20260131}', "{}", "[]", "no JSON"):
                manifest.write_text(text, encoding="utf-8")
                with self.subTest(text):
                    self.assertEqual("fail", check_desktop_python_age(root, pinned).status)
            manifest.unlink()
            self.assertEqual("fail", check_desktop_python_age(root, pinned).status)

    def test_public_release_readiness_reports_local_checks_and_manual_gates(self):
        old_argv = sys.argv
        try:
            sys.argv = ["check_public_release_readiness", "--root", str(ROOT)]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self._on_the_day_of_the_python_pin(), clean_worktree():
                self.assertEqual(check_public_release_readiness(), 0)
        finally:
            sys.argv = old_argv

        output = stdout.getvalue()
        self.assertIn("public_release_readiness=manual_required", output)
        self.assertIn("release_evidence_scope=local_repository_checks_only", output)
        self.assertIn("release_signing_notarization=manual_github_release_environment_gate", output)
        self.assertIn("pass\tgit_repository_state\t", output)
        self.assertIn("pass\trequired_files\t", output)
        self.assertIn("pass\tdesktop_release_workflow\t", output)
        self.assertIn("pass\tsecret_filename_scan\t", output)
        self.assertIn("pass\tpublic_identity_hygiene\t", output)
        self.assertIn("pass\tdesktop_python_age\t", output)
        self.assertIn("manual\tgithub_settings\t", output)
        self.assertIn("manual\tsigning_credentials\t", output)
        self.assertNotIn("release_signing_notarization=pass", output)

    def test_desktop_release_acceptance_isolated_and_honest(self):
        script = (ROOT / "scripts" / "accept_desktop_release.sh").read_text(encoding="utf-8")

        self.assertIn("INFERGRADE_ACCEPTANCE_KEYRING_SERVICE=", script)
        self.assertIn('env -i', script)
        self.assertIn('xcrun stapler validate "$dmg_path"', script)
        self.assertIn('xcrun stapler validate "$app_path"', script)
        self.assertIn('ditto "$source_app_path" "$app_path"', script)
        self.assertIn('"isolated_install_copy": "passed"', script)
        self.assertIn('"packaged_deterministic_bundle": "passed"', script)
        self.assertIn('"synthetic": True', script)
        self.assertIn(
            '"claim_boundary": "Packaged-engine smoke only; not model, runtime, upload, or capability evidence."',
            script,
        )
        self.assertIn('"benchmark_check_ids": ["interactive_chat_v1"]', script)
        self.assertIn('validate-bundle "$deterministic_bundle"', script)
        self.assertIn('"manual_acceptance_remaining"', script)
        self.assertIn('manual-first-success.md', script)
        self.assertIn('A current-model recommendation opens Run with its Hugging Face reference already populated.', script)
        self.assertIn('separates capability, time per task, and whole-run time.', script)
        self.assertIn('urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))', script)
        self.assertNotIn('export IG_ACCEPT_DMG_SOURCE="$DMG_SOURCE"', script)

    def test_public_release_readiness_json_preserves_manual_state(self):
        old_argv = sys.argv
        try:
            sys.argv = ["check_public_release_readiness", "--root", str(ROOT), "--json"]
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), self._on_the_day_of_the_python_pin(), clean_worktree():
                self.assertEqual(check_public_release_readiness(), 0)
        finally:
            sys.argv = old_argv

        payload = json.loads(stdout.getvalue())
        self.assertEqual("manual_required", payload["status"])
        self.assertEqual("local_repository_checks_only", payload["scope"])
        checks = {item["name"]: item for item in payload["checks"]}
        self.assertEqual("pass", checks["git_repository_state"]["status"])
        self.assertEqual("manual", checks["github_settings"]["status"])
        self.assertEqual("manual", checks["signing_credentials"]["status"])
        self.assertEqual("pass", checks["desktop_release_workflow"]["status"])
        self.assertEqual("pass", checks["public_identity_hygiene"]["status"])

    def test_public_identity_hygiene_rejects_retired_brand_and_personal_contact(self):
        retired_brand = "quant" + "bench"
        personal_contact = "brianf888" + "@gmail.com"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.check_call(["git", "init"], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            (root / "SECURITY.md").write_text(
                "Report privately to infergrade@brianfogelson.com.\n",
                encoding="utf-8",
            )
            subprocess.check_call(["git", "add", "SECURITY.md"], cwd=root)
            self.assertEqual("pass", check_public_identity_hygiene(root).status)

            legacy_content_path = root / "notes.txt"
            legacy_content_path.write_text(
                f"Retired project name: {retired_brand}\n",
                encoding="utf-8",
            )
            subprocess.check_call(["git", "add", legacy_content_path.name], cwd=root)
            result = check_public_identity_hygiene(root)
            self.assertEqual("fail", result.status)
            self.assertIn(legacy_content_path.name, result.detail)
            subprocess.check_call(["git", "reset", legacy_content_path.name], cwd=root, stdout=subprocess.DEVNULL)
            legacy_content_path.unlink()

            legacy_path = root / (retired_brand + ".txt")
            legacy_path.write_text("retired compatibility surface\n", encoding="utf-8")
            subprocess.check_call(["git", "add", legacy_path.name], cwd=root)
            result = check_public_identity_hygiene(root)
            self.assertEqual("fail", result.status)
            self.assertIn(legacy_path.name, result.detail)

            subprocess.check_call(["git", "reset", legacy_path.name], cwd=root, stdout=subprocess.DEVNULL)
            legacy_path.unlink()
            (root / "SECURITY.md").write_text(
                f"Report privately to {personal_contact}.\n",
                encoding="utf-8",
            )
            result = check_public_identity_hygiene(root)
            self.assertEqual("fail", result.status)
            self.assertIn("SECURITY.md", result.detail)

    def test_public_release_readiness_fails_for_suspicious_local_secret_filenames(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "VERSION").write_text("0.2.5\n", encoding="utf-8")
            (root / "deploy.key").write_text("not a real secret\n", encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = ["check_public_release_readiness", "--root", str(root)]
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(check_public_release_readiness(), 1)
            finally:
                sys.argv = old_argv

            output = stdout.getvalue()
            self.assertIn("public_release_readiness=fail", output)
            self.assertIn("fail\tgit_repository_state\t", output)
            self.assertIn("fail\tsecret_filename_scan\t", output)
            self.assertIn("deploy.key", output)

    def test_secret_filename_scan_skips_only_generated_desktop_python_runtime(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            generated = root / "apps" / "desktop-runner" / "src-tauri" / "desktop-python"
            generated.mkdir(parents=True)
            (generated / "cacert.pem").write_text("public CA bundle\n", encoding="utf-8")

            self.assertEqual("pass", check_secret_filenames(root).status)

            (root / "deploy.key").write_text("not a real secret\n", encoding="utf-8")
            result = check_secret_filenames(root)
            self.assertEqual("fail", result.status)
            self.assertIn("deploy.key", result.detail)
            self.assertNotIn("cacert.pem", result.detail)

    def test_public_release_readiness_fails_for_dirty_git_worktree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.check_call(["git", "init"], cwd=root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            (root / "VERSION").write_text("0.2.5\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "VERSION"], cwd=root)
            subprocess.check_call(
                ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "init"],
                cwd=root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            (root / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")

            old_argv = sys.argv
            try:
                sys.argv = ["check_public_release_readiness", "--root", str(root)]
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    self.assertEqual(check_public_release_readiness(), 1)
            finally:
                sys.argv = old_argv

            output = stdout.getvalue()
            self.assertIn("public_release_readiness=fail", output)
            self.assertIn("fail\tgit_repository_state\tworktree is not clean", output)
            self.assertIn("dirty.txt", output)


if __name__ == "__main__":
    unittest.main()
