# Keeping llama.cpp current

A llama.cpp build only opens the model architectures that existed when it was
made. When InferGrade's default build falls behind, people cannot run the models
they came for, and our own checks keep passing because they use older models.

That happened in 2026: from October to December the default stayed on v0.6.0
(b11429) while seven newer stable releases came out. It could not open LFM3 or
MiniCPM5-MoE. Nothing raised it, because the policy file tracked candidate builds
but not the build people actually got, and the daily report was never opened.

## When an update is due

`scripts/check_llama_cpp_runtime_policy.py` decides, from
`runtime/llama_cpp_release_policy.json`:

- **A build people get by default is behind.** A newer upstream *stable* release
  (`vX.Y.Z`, not a nightly) has been out for 7 days
  (`intake.update_due_after_days`). The clock starts at the first release
  newer than the pin, so later releases never reset it. Pins marked `user_default` are the ones that
  count. A newer candidate never hides a stale default.
- **The model check is old.** The newest automated canary model was released more
  than 180 days ago (`intake.recent_canary_max_age_days`).

The daily `llama.cpp Runtime Intake` workflow works this out and stays read-only.
After it, `llama.cpp Update Tracking` keeps one GitHub issue open, titled
"llama.cpp runtime update due", while either is true, and closes it afterwards.
If the intake itself fails, a second issue, "llama.cpp runtime intake is failing",
opens instead and closes after the next good run. Neither workflow changes a pin.

Stable releases come out roughly every ten days, so expect to take about every
second one. Take one sooner when a popular new model needs it.

## How to update

1. **Resolve the release.**

   ```bash
   gh api repos/ggml-org/llama.cpp/releases/latest > /tmp/llama-release.json
   python3 scripts/resolve_llama_cpp_release.py \
     --release-json /tmp/llama-release.json --output /tmp/llama-resolved.json
   ```

2. **Start the portable Linux builds first; they take the longest.** Edit the three
   pin lines at the top of `scripts/build_linux_cuda_runtime.sh`, push the branch,
   and dispatch `Portable Linux runtime (glibc 2.28)` on a ref you will not push to
   again (a push to the same ref cancels the build). When every load check passes,
   publish both archives as a pre-release named
   `managed-llama-cpp-<build>-glibc228-<date>`, and save its details with the build
   provenance:

   ```bash
   gh release view <tag> --json assets > /tmp/portable.json
   # add "build_origin": {"upstream_commit", "source_archive_sha256", "build_workflow"}
   ```

3. **Move every pin at once.**

   ```bash
   python3 scripts/update_llama_cpp_runtime_pins.py \
     --release-json /tmp/llama-resolved.json --portable-release /tmp/portable.json
   ```

   The old builds stay installable as "Previous version". So does any build the signed
   runtime catalog rolls back to (b9050 today). If upstream stopped
   publishing a platform, the script stops and names it; pass
   `--last-release-for-dropped` with the last release that had it. Intel Macs are
   in this position: v1.1.1 was the last release with a build for them.

   Then update the `native_managed_default` pin in the policy file. CI fails if the
   policy, manifest and Linux build script disagree.

   Check the archives themselves, and correct any minimum it reports. Upstream can
   change its Linux build host in any release, and a stale minimum lets Runner
   install a build that cannot start:

   ```bash
   python3 scripts/verify_managed_runtime_archives.py --cache-dir /tmp/llama-archives
   ```

4. **Replace old canary models.** Use current models, including at least one whose
   architecture the *outgoing* build cannot open. That is the check that shows the
   update was needed and worked.

5. **Compare old and new on an Apple Silicon Mac**, on current models that both
   builds open: speed, a scored benchmark, thinking on and off, and a follow-up
   question. Then run the models only the new build opens. Record regressions in the
   pull request; a slower or lower-scoring result needs an explanation before merge.
   [`engine-qualification`](engine_qualification.md) (experimental) does most of this with
   written rules and keeps a record. It does not replace the review.

6. **Run the intake by hand** for the release (`release_tag`,
   `verify_candidate_assets`) and read its evidence ladder.

7. **Release the Runner.** The pins are compiled in, so people get them only from a
   new Runner version. Existing installs keep their selected build until the user
   accepts the update: `runtime status` reports `runtime_update`, and Desktop shows
   "Update llama.cpp" on Home.

## What this does not cover yet

- The Linux container image (`containers/llama-cpp`) is still on a March 2026 commit.
  It is marked `user_default`, so the issue stays open until it moves. It needs its
  own change: Runner starts `llama-cli` inside the container, and newer builds open
  an interactive chat there.
- The signed runtime catalog and the older Windows CUDA preview pin have their own
  review steps.
- CI has no GPU. CUDA and Vulkan builds are checked for loading and packaging only.
