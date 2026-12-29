# Signed Runtime Catalog

The catalog lists reviewed llama.cpp builds that Runner can install without a new Runner release. Its trust anchor is
`runtime/catalog/roots/production-v1.json`, and `runtime/catalog/signed/` holds the root, timestamp, snapshot and
targets. **A catalog with an expired role cannot authorize a new installation.** Runner then refuses it until a fresh
generation is published. Installed builds keep working.

## Security model

- Runner embeds the initial root and verifies root, timestamp, snapshot, and
  targets roles with Ed25519 threshold signatures.
- Root is 2-of-3. Timestamp, snapshot, and targets use distinct online keys.
- Metadata has explicit size ceilings, monotonic versions, expiries, and exact
  length/SHA-256 references. Target archives also have exact length/SHA-256.
- Publisher namespaces and allowed origins are root policy. A specialized
  publisher cannot replace an InferGrade target or claim an unauthorized
  origin.
- Each target records build identity, receipt-manifest identity, distribution
  origin, distribution maturity, provenance strength, compatibility assertions,
  and support policy as separate fields.
- Catalog signing authenticates InferGrade's assertion. It is not evidence that
  upstream independently signed a checksum-only archive.

## Promotion

1. Prove the exact archive and full immutable build on supported hardware.
2. Record model-specific compatibility assertions with exact artifact digests
   and evidence bundle ids. Keep the corresponding bounded qualification record
   under `runtime/qualification/`. Do not create generic runtime-equivalence
   cohorts.
3. Edit `runtime/catalog/catalog-source.json` in a separate staging change. New targets need new targets, snapshot and
   timestamp versions.
4. Dispatch `.github/workflows/runtime-catalog-release.yml` from `main`. Separate protected jobs sign the roles, so no
   job sees all three online keys. Root keys are never available to a workflow.
5. Verify the role chain and install in a clean cache. Exercise tamper, expiry,
   rollback, wrong-platform, oversized-target, consent, and rollback tests.
6. Publish all four role files as one reviewed generation. Hub serves the exact
   imported files with ETags; partial publication is not a valid release.

Before using the timestamp key, the builder verifies the signed root,
snapshot and targets chain. Keep `targets.json` beside `snapshot.json` or
pass its location with `--targets`. The proposed timestamp must have more
than seven days and at most 31 days remaining and must expire no later than
any dependency. The release path also checks that signed snapshot and
targets payloads match the staged source. These checks do not reserve a
version or authorize publication.

Always supply the last published generation via `--previous-dir` when
assembling an update. A role at the same version must retain its exact
file bytes, including whitespace. Reformatting can invalidate a refresh
even when the signatures still verify.

The release workflow deliberately uploads a review artifact; it does not push,
merge, deploy, or make the catalog active. Import all four role files and the
projection in one reviewed change, then deploy Hub atomically. A successful
workflow run proves signing and chain verification, not publication.

## Offline and rollback behavior

Runner activates a complete verified generation atomically. Network failure may
use an unexpired last-known-good generation. Expired metadata cannot authorize
a new download, while installed immutable builds and existing run locks remain
usable offline. A catalog target names an exact installed rollback build. A
failed post-install identity check restores that selection; active run locks are
never rewritten.

## Revocation

Set `revoked: true`, add a bounded reason, and publish higher targets, snapshot,
and timestamp versions. Revocation blocks new installs, new run locks, and Hub
catalog trust matching. It does not delete bytes or mutate an already-active
attempt. Recovery is an explicit selection of a different reviewed build.

## Root rotation and compromise

A new root must be signed to the embedded root threshold and its own new
threshold, with exactly the next version. This deliberately bounded client
accepts the rotation only after both checks. A later root generation requires a
Runner release carrying the next trust anchor; the current implementation does
not skip or reconstruct intermediate roots. A compromised online role is replaced through a new root and new role
metadata. Root compromise requires a Runner release with a new trust anchor and
an explicit incident note; metadata alone cannot safely repair a lost root.

## Renewal

Maintainers renew the catalog as [runtime updates](contributing/runtime-updates.md#renew-the-signed-catalog) describes.
