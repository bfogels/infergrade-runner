# Signed Runtime Catalog Operations

Production generation 8 pins llama.cpp b10069 and the exact Prism Bonsai
runtime. Its signatures still verify against the embedded production root.
Its timestamp and snapshot have expired. Runner refuses the catalog for new
installations until a fresh generation is signed, verified and deployed.

The assembled public production trust anchor is preserved at
`runtime/catalog/roots/production-v1.json`. `runtime/catalog/signed/` contains
the same root plus the complete timestamp, snapshot, and targets chain; all
four role files were imported together from signing run `29943352625`.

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
3. Edit `runtime/catalog/catalog-source.json` in a separate staging PR. A
   change to the targets requires new targets, snapshot and timestamp
   versions. For the current expiry recovery, follow the narrower renewal
   procedure below. Keep the target files and qualification records unchanged.
   The current workflow accepts only a generation 8 renewal. A targets
   change requires a separately reviewed extension to the preflight before
   staging or dispatch.
4. Dispatch `.github/workflows/runtime-catalog-release.yml` from `main`. The
   manually approved `runtime-catalog-release` job receives only targets and
   snapshot keys. Its public partial artifact is passed to a separate
   `runtime-catalog-timestamp` job, which receives only the timestamp key and
   emits one complete verified generation plus its trust projection. Root
   private keys must not be mounted or otherwise available. `build-online`
   remains a local review helper; CI uses the split-role commands so no job can
   observe all three operational keys.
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

## Production key ceremony

The production root replaces the unreleased review root at version 1. It does
not preserve the review keys in the public trust chain.

1. Create `root-1` on the encrypted primary offline device, `root-2` in a
   separate encrypted secure-file vault, and `root-3` in a separate
   end-to-end-encrypted password vault. Never place two root private keys on
   the same mounted filesystem.
2. Create timestamp, snapshot, and targets keys in protected operational
   custody. Export only their public descriptors to the ceremony workspace.
3. Run `init-key` once per key. A private key path must be outside the repo;
   the command refuses overwrites and writes mode 0600 private material.
4. Run `prepare-root` with all five public descriptors. Review and hash the
   resulting public-only payload.
5. Run `sign-root` once in each root custody location. Each command verifies
   that its private key matches the named public key and produces a detached
   signature bound to the payload SHA-256.
6. Run `assemble-root` with detached signatures from at least two custodians.
   The initial production root carries all three signatures. The command
   verifies Ed25519 signatures and the fixed 2-of-3 threshold before writing
   `root.json`.
7. Unmount offline custody. Stage the assembled public root, then use the split
   protected workflows for operational signing. Verify the complete role chain
   before release; no workflow or machine should need a root key for this step.

Example command shapes are available from
`python3 scripts/build_runtime_catalog.py <command> --help`. Do not paste
private-key contents into a shell argument, log, issue, CI output, or chat.
The signing helper requires OpenSSL 3.0 or newer and checks the resolved binary
before any key operation. Set `OPENSSL_BIN` to an explicit OpenSSL 3 executable
when the operator's `PATH` contains an older OpenSSL or LibreSSL first.

### Custody and recovery

- `root-1`: encrypted removable media, normally unmounted.
- `root-2`: a distinct encrypted recovery device or secure-file vault under a
  separate account. It must not be a second folder on the `root-1` device.
- `root-3`: a distinct end-to-end-encrypted password vault under a separate
  account. Store its compact PKCS#8 DER encoding as a private password item,
  never as a shared-family credential.
- timestamp: the manual release workflow passes this protected secret only
  to its timestamp job. Verify the environment's branch and approval rules
  before dispatch.
- snapshot and targets: protected release-environment secrets requiring manual
  approval. A catalog content change uses these roles, but not root.
- Loss of one root key leaves the 2-of-3 threshold available. Rotate the lost
  key with the two surviving custodians. Loss of two root keys requires a
  Runner release with a new trust anchor; one surviving key cannot authorize a
  replacement.
- Suspected online-role compromise freezes publication and rotates that role by
  a new root. Suspected root compromise requires a Runner trust-anchor release
  and incident disclosure.

### Online workflow boundaries

- The release and monitoring workflows check out the trusted `main` revision
  with persisted Git credentials disabled. On other refs, the monitor skips
  inspection and the release workflow rejects the dispatch.
- `.github/workflows/runtime-catalog-timestamp-refresh.yml` now only monitors
  the catalog on `main`. The daily run and manual check use no signing keys.
  Both verify the production chain, then report each role's remaining lifetime.
  At 14 days or less the report shows a warning while the check stays green.
  Schedule review of that report and begin renewal during this window. At
  seven days or less the check fails, including while awaiting a replacement.
- `.github/workflows/runtime-catalog-served-check.yml` checks what production
  serves, not the copy on main. Every day it fetches the four public files,
  verifies the chain against the pinned root, compares the bytes with main,
  installs a catalog build into an empty cache on macOS and rolls it back. It
  keeps one GitHub issue open from 14 days before the first expiry, or while
  verification, the install or the rollback fails, and closes it once all pass.
  It has no signing access.
- Use the protected release procedure above to renew the catalog. Only the
  manual release workflow signs metadata. The two online signing jobs retain
  separate keys. An expired snapshot requires a fresh snapshot and timestamp.
- Reserve every signed version, including unimported review artifacts. The
  former daily workflow signed multiple timestamp version 9 payloads from
  generation 8. Do not sign timestamp version 9 again. Check signing history
  before staging a replacement and stop if the proposed version was used.
- Confirm the served role digests after the coordinated import and deployment.
  Monitoring the repository does not establish what clients receive.

## Why generation 8 lapsed

Generation 8 went live on July 22, 2026 with a timestamp good until August 20
and a snapshot good until October 20. Two things went wrong:

- From August 6 to 12 a scheduled job signed new timestamps, but only as workflow
  artifacts. Nobody imported and deployed them, so clients never received one.
- From August 13, a week before expiry, the same workflow's own expiry check
  failed. Signing depended on that check, so it stopped exactly when renewal
  became urgent. Every daily run has failed since, and none opened an issue.

Signing moved out of that workflow on December 13, which left a monitor only.

The policy still needs a person. A timestamp may live at most 31 days and each
renewal is signed, imported and deployed by hand, so someone must do this about
once a month. Automating timestamp-only renewal, or allowing a longer timestamp
lifetime, is an open decision for the repository owner.

## Renewal runbook

| Step | Owner |
| --- | --- |
| Watch the tracking issue, stage and review the renewal | Any maintainer |
| Merge the staged source to `main` | Repository owner |
| Approve `runtime-catalog-release` (targets and snapshot keys) | Repository owner |
| Authorize timestamp signing before dispatch (automatic after release approval unless a reviewer is configured) | Repository owner |
| Import into Runner and Hub, deploy Hub | Repository owner |
| Root keys | Repository owner, offline. Not used in a renewal. |

1. Stage it within a few days of signing, on a full, freshly fetched checkout:
   `python3 scripts/stage_runtime_catalog_renewal.py`. On a Mac, set
   `OPENSSL_BIN` to an OpenSSL 3 binary first. The script advances only the
   snapshot and timestamp, goes past every version in the history of `main` and
   the current branch, runs the keyless preflight and prints the last moment the timestamp can still be
   signed. Commit on top of `main` and run
   `python3 -I -B scripts/check_catalog_reservations.py` before merging. That
   check decides whether the versions are free.
2. Review and merge that one-file change to `main`. This reserves the versions.
   If the signing window passes after that, run the script again.
3. Verify both environments restrict deployment to `main` and check the
   required reviewers before dispatch. Obtain authorization for all three
   operational keys together. Dispatch `runtime-catalog-release.yml` from the
   reviewed `main` commit. Approval of `runtime-catalog-release` releases
   targets and snapshot signing. The separate timestamp job can then sign
   automatically unless its environment also requires review.
   Download `runtime-catalog-generation-<run id>` and check
   `SHA256SUMS`.
4. Rehearse on a Mac before publishing, using an empty cache:
   `python3 scripts/smoke_runtime_catalog_install.py --cli <infergrade-runner>
   --output <new folder> --catalog-dir <generation folder>`.
5. Import the four role files into `runtime/catalog/signed/` in Runner and Hub,
   with the trust projection, and set the source back to `active`. Deploy Hub.
6. Compare all four served file hashes with the verified generation.
   Check live Cache-Control headers before declaring convergence. For example,
   snapshot freshness of 3,600 seconds plus 14,400 seconds of stale-while-revalidate
   allows up to five hours of pre-cutover responses. Timestamp freshness alone
   cannot establish convergence. Recheck after the longest window or an authorized
   coordinated cache purge. Dispatch `runtime-catalog-served-check.yml` and
   confirm clean installation, rollback and tracking issue closure. If responses
   disagree, preserve the signed generation and resolve cache or origin drift.
   Never roll a client back to expired metadata.

## Renewing the generation 8 snapshot and timestamp

Use this path only for an unchanged production root and unchanged targets 8.
Land the monitoring and preflight tooling on main first. Check the signing
history separately for dispatches or manual signatures outside the repository.
A Git history check cannot establish that those signatures never occurred.

Set the source status to `staged_candidate`, advance the snapshot and
timestamp versions, and set both expiries explicitly. Timestamp 9 is
unavailable. The timestamp must expire no later than the snapshot, which
must expire no later than either targets or root.

The manual release workflow runs the following check before either protected
job can start. To reproduce it on a clean checkout of the staged main revision
with full history, run `python3 -I -B scripts/check_catalog_reservations.py`.
This reads public metadata
and uses no signing keys. It checks committed inputs, active signatures,
the proposed expiry window and first-parent history from the generation 8
activation in #425. A shallow checkout or a different lineage fails.

A staging commit reserves its versions even after a revert. Changing the
root, builder or release workflow during staging requires new versions.
If the check refuses a version, investigate the history before restaging.
Successful preflight alone does not authorize signing or establish that
a candidate was published. Verify exact signed bytes at assembly and import.

## Production gate

Completed production-source gates:

- production root version 1 carries all three signatures under the fixed 2-of-3
  policy;
- targets, snapshot, and timestamp version 8 were produced by split protected
  environments and imported byte-for-byte from signing run `29943352625`;
- daily expiry monitoring is separate from protected signing;
- generation 8 is a historical chain verification fixture. Its timestamp and
  snapshot have expired. A clean installation requires a fresh generation.

Remaining delivery gates:

- land the monitoring workflow on `main` before activating a new generation.
  Until then the previous scheduled signer can still run;
- land the keyless preflight on main before staging a source change.
  Keep strict rollback and same-version byte checks in place;
- verify and import the fresh role files and trust projection into Runner and
  Hub together. After deployment, check the public catalog digests and ETags
  again once any previous responses have expired from caches;
- verify a real Result shows one compact “InferGrade-pinned runtime” indicator.

The b10069 target is qualified by exact local, unpublished standard-depth
MiniCPM5-1B Q4_K_M, Gemma 4 E4B Q4_0, and Gemma 4 12B Q4_K_M bundles. The
Prism target is separately qualified only for exact Bonsai-27B Q1_0 without
optional DSpark acceleration. The records under `runtime/qualification/`
deliberately do not claim family-wide or cross-platform compatibility.
