# Releasing

For maintainers. A release is one versioned bundle that the Hub can pin:

- release-tagged runtime images
- a release manifest with checksums
- the Runner-owned contract bundle

## Before A Release

Run from a clean checkout:

```bash
./scripts/test_all.sh
python3 ./scripts/check_public_release_readiness.py
gitleaks detect --source=. --redact --no-banner --exit-code 1
```

`check_public_release_readiness.py` should end with `manual_required`, not `fail`. It cannot see GitHub's settings, so check there:

- workflow tokens are read-only by default, and workflows from forks need approval;
- secret scanning and push protection are on, and `main` is protected;
- the `release` environment accepts deployments from `main` only and needs a maintainer's review;
- signing and notarization secrets exist only in that environment.

Then confirm that [third-party licences](third-party-licenses.md) are current and that the README tells what works from what is a preview.

Windows and Linux packages that a pull request built are not supported public installers.

## Versioned Release Bundle

Pushing a `v*` release tag or deliberately dispatching
`.github/workflows/release-bundle.yml` builds the versioned bundle. The workflow:

1. installs the Runner package
2. checks all version declarations against `VERSION`
3. exports the Runner release bundle for `$(cat VERSION)`
4. uploads `dist/releases/$(cat VERSION)/` as a GitHub Actions artifact

The default tagged artifact includes the contract bundle and release manifest with image references. It does not build or upload Docker image archives unless a maintainer deliberately dispatches the workflow with `include_image_archives=true`. Ordinary `main` promotions do not create release-bundle artifacts.

Tag-triggered release, contract, and container workflows fail unless the tag is
exactly `v$(cat VERSION)` and the tagged commit belongs to fetched `main`
history. This prevents a mistyped tag from publishing container and bundle
artifacts under different versions. The manual portable-image bundle receives a
larger bounded timeout because it cold-builds and exports all canonical images;
the normal tagged bundle retains the shorter limit.

`VERSION` is the human-edited release version. Some package managers still require static manifest versions, so after changing `VERSION`, run:

```bash
python3 ./scripts/sync_versions.py
python3 ./scripts/sync_versions.py --check
```

CI runs the same check and fails if any required package manifest copy is stale.
If `contract_version` changed since the last release, the Hub that accepts the new number has to be
[deployed first](contracts.md#change-it).
Pull requests to `main` may be version-neutral source promotions. When such a PR
does change `VERSION`, CI still requires a forward version bump; an unchanged
`VERSION` does not turn an ordinary promotion into a release.

Every push to `main` also runs the trusted `sync-main-to-develop.yml`
workflow. If `develop` is simply behind, the workflow opens an ancestry-only
`main -> develop` PR. If both branches advanced, it creates a temporary
integration branch from `develop`, merges `main` there and dispatches protected
CI and secret scanning for that exact commit. Both paths leave the PR open.
Before merging, obtain independent review of the exact revision, confirm
the base and head are unchanged and verify all required checks passed.
Conflicts create a visible maintenance issue; neither long-lived
branch is force-pushed, and unreleased `develop` work is never merged into
`main`. CI rejects new PRs into `develop` while this ancestry invariant is
unsatisfied.

Local equivalent:

```bash
./scripts/build_release_bundle.sh
```

After the exact promoted `main` commit receives its immutable `vX.Y.Z` tag, let the tag-triggered workflow publish all five canonical container tags, then verify that they are anonymously readable:

```bash
INFERGRADE_IMAGE_TAG="$(cat VERSION)" ./scripts/verify_release_images.sh
```

The verifier requests anonymous GHCR pull tokens directly, checks every runtime and capability image through the OCI Distribution API, and prints immutable index, Linux/amd64 manifest, and image-config digests for the release record. Do not distribute a Runner version whose matching images fail this check.

Before a public release candidate, also run the acceptance summary:

```bash
python3 scripts/run_product_acceptance.py
```

The resulting JSON separates autonomous source/test/package evidence from the
manual macOS, specialized-model, and physical NVIDIA lanes. A passing autonomous
status must not be described as hardware or model-compatibility proof.

## Desktop App Release

Maintainers deliberately dispatch `.github/workflows/desktop-runner-release.yml`
from `main` after the versioned source promotion and local release checks are
complete. Ordinary pushes and documentation promotions do not publish desktop
artifacts. The workflow:

1. resolves the desktop app version from `VERSION`
2. refuses a non-`main` dispatch, a version override that differs from the checked-out `VERSION`, or a `vX.Y.Z` tag that does not resolve to the dispatched commit, then anonymously verifies all matching GHCR image tags before spending signing or build time
3. builds the platform sidecar and desktop packages independently on macOS, Windows, and Linux hosts
4. Developer ID signs every Mach-O executable and library in the bundled macOS Python runtime with hardened runtime and a secure timestamp, reseals its integrity receipt, signs and notarizes the Apple Silicon app and updater, then verifies the bundle and DMG with `codesign`, Gatekeeper assessment, and stapled notarization-ticket checks
5. performs OS-native package acceptance: MSI administrative install plus NSIS install and launch on Windows, and `.deb` install plus AppImage extraction and launch under Xvfb on Linux; both lanes execute the packaged sidecar self-test with system-Python discovery blocked and require the pinned bundled runtime receipt
6. gives the verified packages stable public names and uploads each platform set as a short-lived workflow artifact
7. waits for every platform job, combines their checksums into one exact release manifest, and creates Sigstore-backed GitHub build-provenance attestations for the final asset set
8. verifies the attestation signer workflow and `main` source-ref policy, then creates or resumes the draft release for the exact `vX.Y.Z` tag
9. removes draft assets outside the exact checksummed set, redownloads and verifies the full draft, then publishes it as an immutable versioned GitHub release
10. redownloads the published versioned asset set, verifies checksums and provenance again, and probes the stable updater, macOS DMG, Linux `.deb`, Linux AppImage, and any explicitly published Windows preview through GitHub's `releases/latest` redirect

The desktop release deliberately does not fall back to older capability images. Scorer and dataset containers are part of the benchmark protocol identity; publishing an app whose matching tags are missing would either break selected benchmarks or silently change their evidence basis.

Linux x86_64 and Windows x64 packages are published only after their install, sidecar and launch checks pass, and the Windows
installers only with a valid Authenticode signature. These checks run on hosted machines. They do not prove CUDA, GPU
detection, model execution or a Hub upload.

[Desktop distribution](desktop-distribution.md) describes the packages, signing and update channel.

The protected GitHub workflow must not fall back to ad-hoc macOS signing or skip notarization. Local developer builds can still use ad-hoc signing, but any DMG published for users must be Developer ID signed, notarized, and verified on a clean macOS machine before external distribution.

Release signing and notarization secrets must live in the GitHub `release` environment, not as broad repository secrets. The `release` environment should be restricted to deployments from `main`. When the repository plan supports it, add required maintainer review to the environment before jobs can access the signing secrets.

The release workflow accepts either Apple ID app-specific password notarization credentials or App Store Connect API-key credentials. It imports the signing certificate into an ephemeral, job-scoped keychain and requires exactly one valid Developer ID Application identity. Before the full build it checks that the certificate opens with its password. The workflow file names the inputs.

If a downloaded DMG produces the macOS "`InferGrade Runner.app` is damaged and can't be opened" dialog, discard that artifact. Do not ask users to bypass Gatekeeper. Rebuild through the protected release workflow, confirm Developer ID signing and notarization completed, and re-test the DMG on a clean macOS machine.

### Recover A Certificate Secret Failure

When the workflow fails at `Validate Apple signing certificate password`, fix the certificate and password as a pair. Do not rotate only one of the two secrets.

1. Export the Developer ID Application certificate from Keychain Access as a password-protected `.p12`.
2. Verify that the exported file opens locally with the same password you will store in GitHub:

   ```bash
   openssl pkcs12 -in ~/Desktop/infergrade-developer-id-application.p12 -nokeys >/dev/null
   ```

3. Base64-encode the verified `.p12` without line wrapping:

   ```bash
   base64 -i ~/Desktop/infergrade-developer-id-application.p12 | tr -d '\n' > ~/Desktop/infergrade-developer-id-application.p12.b64
   ```

4. Update both secrets in the protected GitHub release environment: the contents of the `.p12.b64` file, and the password that you just checked. Then delete both local files.

After you update the certificate and password secrets together, deliberately dispatch the `Desktop Runner Release` workflow from `main`. A passing preflight only proves the certificate opens; the workflow must still complete signing, notarization, Gatekeeper assessment, stapled-ticket checks, and anonymous updater verification before the DMG is user-ready.

### Verify Published Desktop Artifacts

After the protected workflow publishes the immutable versioned Desktop release,
download its files into one directory and verify the local manifests:

```bash
scripts/verify_desktop_release_artifacts.py \
  --directory /path/to/downloaded/vX.Y.Z \
  --require-dmg \
  --require-updater
```

This check verifies `SHA256SUMS`, confirms the updater manifest points at a local updater archive, and confirms the updater signature artifact exists and is non-empty. It is a manifest consistency check only. It does not replace Developer ID signing, notarization, Gatekeeper assessment, stapled-ticket checks, or clean-machine launch smoke.

Verify the published build provenance for an individual downloaded asset with:

```bash
gh attestation verify /path/to/InferGrade.Runner.Linux-x86_64.AppImage \
  --repo bfogels/infergrade-runner \
  --signer-workflow bfogels/infergrade-runner/.github/workflows/desktop-runner-release.yml \
  --source-ref refs/heads/main
```

## Prepare The Release Images

Build the release-tagged local images:

```bash
bash ./scripts/build_release_images.sh
```

Export the resulting OCI archives:

```bash
bash ./scripts/export_release_images.sh
```

By default this uses `$(cat VERSION)`; set `INFERGRADE_IMAGE_TAG` to override it.

This writes archives under:

```text
dist/images/$(cat VERSION)/
```

## Export The Release Bundle

Generate the local release bundle:

```bash
./scripts/build_release_bundle.sh
```

This writes the pinned bundle under:

```text
dist/releases/$(cat VERSION)/
```

The release bundle includes:

- `release_manifest.json`
- `contract/contract_manifest.json`
- vendored schemas/examples/docs from the Runner contract bundle
- copied OCI image archives when they were exported locally
- checksums for bundled contract files and image archives

## Import The Pinned Release Into The Hub

The Runner release ends with a verified bundle. Hub maintainers import that
exact bundle separately. Before changing a pin, compare the signed catalog
files with the versions already served by Hub. Stop if the import would
remove a role or roll back a renewal.

The Hub snapshot records the import in these files:

- `schemas/contract_manifest.json`
- `schemas/contract_source.json`
- `schemas/release_manifest.json`
- `schemas/release_source.json`

## Verify The Golden Path

At minimum, verify:

1. Runner tests pass.
2. A real, non-simulated capability canary produced by the release candidate has complete benchmark coverage and exact Runner-authored protocol identity:

   ```bash
   PYTHONPATH=python/runner-core/src \
     python3 scripts/verify_benchmark_protocol_identity.py /path/to/canary/bundle
   ```

   The verifier recomputes every per-check fingerprint and the aggregate fingerprint. It fails closed on missing identity, partial coverage, non-completed checks, a bundle without capability evidence, or any mismatch between the manifest's result files and their scored benchmark identities. A passing check proves the bundle is internally bound to its exact benchmark inputs, scoring policy, generation contract, and Runner registry version; it does not prove benchmark quality, model capability, cross-hardware equivalence, or repeatability.
3. Hub tests pass after importing the release.
4. The Hub exposes the pinned release through `/releases/current` and `/client-config`.
5. The generated local listener command defaults to the pinned release image instead of `:local`.

## Notes

- `:local` images remain a development convenience, not the product golden path.
- Apple Silicon native benchmarking remains an explicit separate lane because Metal is not exercised by the containerized local path.
