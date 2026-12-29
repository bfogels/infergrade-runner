# Runtime updates

For maintainers: how to move the pinned llama.cpp builds, and how to renew the signed catalog.

## Update llama.cpp

A default build that falls behind cannot open new models. `scripts/check_llama_cpp_runtime_policy.py` decides from
`runtime/llama_cpp_release_policy.json` when an update is due, and a daily workflow keeps an issue open while one is.

1. Resolve the release:

   ```bash
   gh api repos/ggml-org/llama.cpp/releases/latest > /tmp/llama-release.json
   python3 scripts/resolve_llama_cpp_release.py --release-json /tmp/llama-release.json --output /tmp/llama-resolved.json
   ```

2. Build the portable Linux packages first, since they take longest. Set the three pins at the top of
   `scripts/build_linux_cuda_runtime.sh`, dispatch the portable Linux workflow, publish both archives as a pre-release, and
   save `gh release view <tag> --json assets` with a `build_origin` entry (`upstream_commit`, `source_archive_sha256`,
   `build_workflow`) as `/tmp/portable.json`.
3. Move every pin at once, set the `native_managed_default` pin in the policy file, and check the archives:

   ```bash
   python3 scripts/update_llama_cpp_runtime_pins.py --release-json /tmp/llama-resolved.json --portable-release /tmp/portable.json
   python3 scripts/verify_managed_runtime_archives.py --cache-dir /tmp/llama-archives
   ```

   If upstream stopped building a platform, the script says so. Pass the last release that had it with
   `--last-release-for-dropped`.
4. Replace old test models with current ones, including one whose architecture the outgoing build cannot open.
5. Compare the old and new build on current models: speed, a scored benchmark, thinking on and off, a follow-up question.
   `infergrade --all engine-qualification --help` does most of this. Explain a slower or lower result before merging.
6. Release Runner. The pins are compiled in, and existing installs keep their build until the user accepts the update.

CI has no GPU, so CUDA and Vulkan builds are checked for loading and packaging only.

`scripts/build_linux_cuda_runtime.sh` builds for an older system library (`INFERGRADE_RUNTIME_ABI=glibc228` or `ubuntu22`). It
fails if a packaged file needs a newer one, or links a library that is not bundled.

## Renew the signed catalog

Signing keys, their custody and the approvals are not described here.

1. On a full, fresh checkout, stage the renewal with `python3 scripts/stage_runtime_catalog_renewal.py`. It advances the
   snapshot and timestamp past every version already used, and prints how long the timestamp can still be signed. It
   needs OpenSSL 3; set `OPENSSL_BIN` where another version comes first.
2. Commit on top of `main` and run `python3 -I -B scripts/check_catalog_reservations.py`. It decides whether the versions
   are free. A staged version stays reserved, also after a revert. Never sign a version twice.
3. After review and merge, dispatch `runtime-catalog-release.yml` from `main`. Check `SHA256SUMS` of the artifact.
4. Rehearse with an empty cache: `python3 scripts/smoke_runtime_catalog_install.py --cli <infergrade-runner>
   --output <new folder> --catalog-dir <generation folder>`.
5. Import all four role files and the trust projection into Runner and Hub in one reviewed change, and deploy the Hub.
6. Compare the four served files with the verified generation, after the longest cache time has passed. Dispatch
   `runtime-catalog-served-check.yml`. Never roll a client back to expired metadata.

`runtime-catalog-timestamp-refresh.yml` checks the remaining lifetime every day and signs nothing. It warns at 14 days
and fails at seven. `runtime-catalog-served-check.yml` checks daily what production serves and keeps one issue open
while something is wrong.
