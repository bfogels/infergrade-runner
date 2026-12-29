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

## The capability index's own pin

Everything above is about the build that Runner installs for people. The capability index and the public-harness lane fetch a server of their
own, from `runtime/llama_cpp_index_builds.json`: one `current` build, and the builds before it. A run fetches only the current one. The others
stay in the table so that their results are still known as made on a pinned build. The two pins are moved separately, and may differ.

**When it may move: before a collection of results starts, or after it ends. Never during one.** The build is part of the setup that results
share, and two builds may word a reply differently, so results from both sides of a move are not pooled. An index definition does not name the
build, so a new definition is no reason to move it, and a move needs no new definition.

A run folder stays with the server that made it: the digests of `llama-server` and of the libraries beside it, as each benchmark's own record has
them. Opened again under another one, it is refused before anything is fetched or written, and the message names the build. That build goes on
with it by `--server-binary`. `report`, `compare`, `pool` and `migrate` read any folder and name the build that asked, whatever is pinned.

1. **Choose a release.** The newest that has been out for at least three days without a reported fault in what the index uses: chat templates and
   the parsing of thinking and tool calls, sampling, the KV cache with several slots, Metal and CUDA. Any `bNNNNN` build will do; it need not be a
   `vX.Y.Z` release. Compare `tools/server/README.md` and `common/arg.cpp` of the two builds for the options in `public_harness._plain_command`.

2. **Write the entry**, on a branch. This is the only file that a move changes:

   ```bash
   python3 scripts/propose_llama_cpp_pin.py b13714
   ```

   It downloads the archives, computes their digests, compares them with GitHub's and prints what is left to do. It also records the digests
   of the server and of its libraries inside each archive, by which a report names what ran. A report is tied to a build by both together:
   `llama-server` only loads its libraries, and b13368 and b13714 have the very same one.

3. **Linux.** InferGrade builds its own archives, because upstream's CUDA build does not start on Ubuntu 22.04. Until they are published, a worker
   on Linux does not offer the index, `plan` and `run` end at once, and each of them and `infergrade doctor` say that the build has no server for the machine. Push the branch, run the workflow on it (about two hours), publish both
   archives and run the script again, which adds them:

   ```bash
   gh workflow run portable-linux-runtime.yml --ref <branch> -f index_build=b13714
   gh run download <run> --dir linux
   gh release create managed-llama-cpp-b13714-glibc228-<yyyymmdd> --prerelease linux/*/llama-b13714-bin-glibc228-*-x64.tar.gz
   python3 scripts/propose_llama_cpp_pin.py b13714
   ```

4. **Compare old and new on each kind of machine that will collect results**, with one small model. `--server-binary` takes the old server,
   which an earlier run left in its `--files` folder:

   ```bash
   infergrade capability-index measure-at-once --model lfm3-1.7b --files FILES --every-number --ceiling 16
   infergrade capability-index run --model lfm3-1.7b --files FILES --tier quick --components mmlu_pro,ifbench \
     --reply-limit mmlu_pro=3072 --reply-limit ifbench=3072 --slots 4 --seed 1 --output runs/new-1
   ```

   Run the second command twice on each build. A shorter limit is quicker, but then every reply of a thinking model is cut off and nothing is
   graded. With several questions at once no build repeats all of its replies, so the old build against itself is the measure; with `--slots 1`
   a build should. The new build has to start, finish and be verified, keep thinking apart from the answer, repeat its
   own replies as well as the old one repeats its own, and be about as fast. Its log has to write the sampler chain as before,
   because a reader of public results compares that line word for word. Replies may differ between the builds. Look at each grade that changed.
   [`engine-qualification`](engine_qualification.md) judges more, with written rules, and takes longer.

## What this does not cover yet

- The Linux container image (`containers/llama-cpp`) is still on a March 2026 commit.
  It is marked `user_default`, so the issue stays open until it moves. It needs its
  own change: Runner starts `llama-cli` inside the container, and newer builds open
  an interactive chat there.
- The signed runtime catalog and the older Windows CUDA preview pin have their own
  review steps.
- CI has no GPU. CUDA and Vulkan builds are checked for loading and packaging only.
