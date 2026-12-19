# Managed llama.cpp Runtime

The managed-runtime lane provides a controlled managed-runtime path for users who want a known-good `llama.cpp` path without silent machine changes.

## Commands

Inspect the Runner-owned manifest:

```bash
infergrade install-runtime --runtime llama.cpp --list
```

The Rust CLI also exposes the shared engine manifest and status:

```bash
infergrade-runner runtime list
infergrade-runner runtime channels
infergrade-runner runtime status
infergrade-runner runtime install
```

Reviewed runtime candidates can also be delivered through the signed catalog
without a Runner release. Catalog metadata uses separate root, timestamp,
snapshot, and targets roles with Ed25519 thresholds, expiry, monotonic versions,
exact metadata and archive length/digests, publisher namespaces, and revocation.
The install command names the exact consented build; it will not accept blanket
consent or silently change the active selection:

```bash
infergrade-runner runtime catalog-verify \
  --catalog-dir <metadata-dir> --pinned-root <root.json> --cache-dir <cache-dir>
infergrade-runner runtime catalog-install \
  --catalog-dir <metadata-dir> --pinned-root <root.json> --cache-dir <cache-dir> \
  --target <target-name> --consent-build <runtime-build-sha256>
```

Metadata refresh activates one complete verified generation atomically. An
unexpired last-known-good generation remains usable during network failure;
expired metadata cannot authorize a new install. Already-installed immutable
builds and active per-run locks continue offline. Exact rollback re-selects a
previously archived build without rewriting any active run lock:

```bash
infergrade-runner runtime rollback --runtime-build-id <sha256>
```

### Maintainer candidate qualification

Maintainers can materialize a reviewed upstream candidate into a new isolated
cache before running an exact-artifact qualification. This is deliberately not
a normal Runner install command and it cannot promote or authenticate a signed
catalog target:

```bash
cargo run -p infergrade_runner_engine --bin materialize-runtime-candidate -- \
  --manifest-entry <candidate.json> \
  --archive <reviewed-runtime.tar.gz> \
  --runtime-cache-dir <new-or-empty-qualification-cache> \
  --consent-archive-sha256 <exact-archive-sha256>
```

The tool accepts only `reviewed_candidate` or `upstream_release` entries for the
current host, requires a declared archive length, caps local archives at 2 GiB,
verifies the exact digest through the shared install engine, and refuses
non-empty or symlinked cache directories. It also rejects `infergrade_stable`
and every non-null `catalog_assertion`: signed catalog targets must use the
catalog verification and install path above. A successful materialization is
only a checksum-verified immutable local package. Compatibility still requires
an exact model/protocol canary and benchmark receipt; catalog activation,
support promotion, result publication, and release remain separate decisions.

The read-only `llama.cpp Runtime Intake` workflow can run the same composition
for an exact `bNNNN` release through manual dispatch. Its macOS and Linux lanes
verify the official archive, run a version smoke, materialize an isolated
immutable package, and upload a path-free candidate receipt. The Windows lane
retains its archive/version receipt because the candidate materializer is
intentionally tar.gz-only. No lane writes repository contents, catalog
metadata, releases, or support policy, and none of these package checks proves
model compatibility.

After all manual platform lanes pass, the workflow emits one candidate evidence
ladder. It keeps release discovery, archive identity, native version execution,
immutable materialization, exact recent-model canaries, exact benchmark
qualifications, signed catalog policy, and support promotion as separate gates.
The first incomplete gate is named as the next review action; the report never
promotes a runtime automatically.

`runtime/catalog/signed/` is currently a review-candidate root. Before
production distribution, it will be replaced by a new production root version
1 under the detached ceremony in `runtime_catalog_operations.md`; unreleased
review keys will not enter the production trust chain. The timestamp role must
also have an automated refresh owner.

Preview the install plan:

```bash
infergrade install-runtime --runtime llama.cpp
```

Select existing binaries as the managed runtime:

```bash
infergrade install-runtime --runtime llama.cpp --select-existing \
  --llama-cpp-cli-path /opt/homebrew/bin/llama-cli \
  --llama-cpp-server-path /opt/homebrew/bin/llama-server
```

For the Windows CUDA preview runtime, selection records the CUDA binary set and
preview support tier, and it requires `llama-cli.exe`, `llama-server.exe`, and
`llama-perplexity.exe` from the same selected runtime directory or explicit
paths. InferGrade still does not download CUDA binaries until a pinned checksum
exists and the candidate review gate passes. The current candidate metadata can
record release URLs and release-asset SHA-256 digests while archive inspection,
license/runtime-DLL distribution review, Windows/NVIDIA smoke, Hub upload,
Result review, and support export remain pending.

The legacy Python/runner-core command keeps an execute gate:

```bash
infergrade install-runtime --runtime llama.cpp --execute
```

The Rust CLI command is itself the explicit user action:

```bash
infergrade-runner runtime install
```

## Safety Rules

- No legacy install or upgrade happens unless `--execute` is passed.
- No Rust managed install happens unless `infergrade-runner runtime install` is run explicitly.
- Runtime channel changes and updates are manual. The shared engine exposes `infergrade_stable`, `reviewed_candidate`, `previous_release`, `upstream_release`, `local_binary`, and `experimental` channel policy so Desktop and CLI can render the same safety model.
- Upstream discovery is automated but promotion is not. The daily runtime-intake workflow reports new llama.cpp candidates and pin age without silently changing a user's selected runtime. A weekly or explicitly dispatched proof lane downloads the official macOS arm64, Linux x64, and Windows CPU x64 archives once per exact tag and verifier revision, verifies GitHub's digest, bounded extraction, and expected tools, then caches those receipts. The Linux archive gets a native `--version` smoke, a pinned 1.2 MB synthetic llama-architecture control, and an exact pinned MiniCPM5 1B Q4_K_M load/generation canary capped at 1 GiB. The recent canary proves only that exact artifact on Linux CPU; native macOS/Windows version smokes, chat-template behavior, benchmark correctness, and every other recent architecture remain separate gates. No intake result promotes a runtime automatically.
- Managed runtime packages are immutable and content-addressed under
  `~/.cache/infergrade/runtimes/llama.cpp/builds/<runtime_build_id>/`. Installing
  different bytes under the same release label creates another build instead
  of replacing the existing package.
- `selected_runtime.json` is only the user's preferred/default runtime. A real
  native runner-core benchmark resolves that preference into a private
  per-attempt lock before backend execution; changing the preference cannot
  change a resumed run. The separate Rust CLI native-first-run preview remains
  experimental and declares `runtime_receipt_not_recorded` until it adopts the
  same binding.
- Per-attempt locks live outside uploaded bundles under
  `~/.cache/infergrade/runtimes/llama.cpp/locks/`. Results contain a path-free
  receipt with the exact build id, executable-role digests, execution-tree
  digest, origin, maturity, and provenance strength. The full managed-package
  manifest is stored once in `artifacts/receipts/runtime_receipt.json` and sent
  once as the bounded `runtime_receipt_artifact` Hub upload field.
- Build identity is a qualified content identity: it covers the normalized
  bytes plus platform, runtime interface, and declared content scope. Executable
  role assertions and support policy are recorded alongside it but do not enter
  the digest. Advanced selected binaries use synthetic receipt names so private
  executable basenames are not published.
- A managed provenance claim is accepted only when the selection points to the
  expected content-addressed build, identity-only build manifest, and matching
  immutable source assertion. Source assertions are keyed separately so the
  same execution bytes may be promoted, aliased, or obtained through another
  reviewed archive without changing or conflicting with build identity. The
  receipt carries the source-assertion id, managed runtime id, and verified
  source archive digest. Legacy or malformed selections are downgraded to a
  selected-binary local fingerprint.
- Runner verifies every locked file before backend execution and again after
  the run. Mutation or a missing lock fails the attempt; it never triggers a
  silent runtime substitution. Resume verifies the saved lock and marks the
  same attempt active again before backend execution.
- Before a per-attempt lock exists, Doctor treats a saved selection as
  authoritative and will not hide a missing selected executable behind a
  same-named binary on `PATH`. Desktop can explicitly repair that selection:
  it reinstalls the same signed-catalog target when the saved assertion is
  valid, otherwise installs the pinned managed fallback, then asks Hub to
  requeue the failed run so artifact, runtime, and model checks all repeat.
  The structured failure sent to Hub names the selection source without
  including the local executable path.
- Clearing a selected runtime removes only the mutable preference. It never
  deletes immutable managed bytes. Cross-process leases, crashed-run recovery,
  inventory, and safe pruning remain a separate lifecycle feature; until that
  protocol exists, retention is deliberately conservative.
- Explicit CLI paths and `INFERGRADE_LLAMA_CPP_*` environment variables override managed selection.
- Doctor reports whether native binaries came from `custom_path`, `environment_path`, `managed_runtime`, or `system_path`.
- `runtime/llama_cpp_native_releases.json` holds every managed pin: current builds, and the previous generation as `previous_release` for rollback. Each has a SHA-256 digest, expected binaries and compatibility notes. Signed-catalog b10069 is a separate reviewed candidate with exact MiniCPM5 and Gemma 4 qualification only.
- `infergrade-runner runtime status` reports `runtime_update: available` when a runtime InferGrade installed is older than the current pin. Nothing is downloaded or switched until the user asks. A binary the user selected is never reported as old.
- Rust managed runtime install is explicit: it downloads only after a user command/action, verifies SHA-256, extracts into the InferGrade runtime cache, checks expected binaries, runs a version smoke, and writes the selected runtime record.
- The upstream GitHub release asset digest is useful, but it is not an independent signature. Do not describe the runtime as independently signed until a signature lane exists.
- A signed InferGrade catalog authenticates InferGrade's target assertion; it
  does not transform an upstream checksum-only archive into an upstream-signed
  artifact. Build identity, compatibility evidence, origin, maturity,
  provenance strength, and support policy remain separate facts.
- Existing local binaries remain an advanced path. Their exact selected binary
  set is fingerprinted and locked, but it carries `local_fingerprint_only`
  provenance rather than a managed-package or signature claim.
- Broader platform manifests should be added only after clean-machine validation.
