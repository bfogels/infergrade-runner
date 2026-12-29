# Windows With NVIDIA

**Preview.** Runner installs a pinned CUDA build of llama.cpp on Windows and refuses to pass off a CPU run as a GPU run. No
complete benchmark on a real Windows machine with an NVIDIA card has been recorded yet, so whether it works there, and how
fast, is unproven.

## What Happens

1. **Runner picks the CUDA build** if `nvidia-smi` is on the `PATH`. That is upstream llama.cpp v1.2.0 (b13368) for CUDA
   12.4, the entry `llama-cpp-b13368-windows-x86_64-cuda` in `runtime/llama_cpp_native_releases.json`.
2. **It downloads two files from llama.cpp's GitHub release**, about 390 MB each: the build, and NVIDIA's CUDA libraries.
   This happens when you choose **Make ready** in the desktop app, or start listening while no llama.cpp is set up. A build that
   you selected before is not replaced. A private benchmark downloads no build, so set one up first.
3. **It checks them before use.** Size and SHA-256 of both files must match, all four programs must be there, and each
   must start with `--version`. These are upstream's digests, not a signature.
4. **A listener checks the card.** The build must list a CUDA device, or listening does not start.
5. **The benchmark checks the card again.** llama.cpp's own log must show a CUDA device and at least one layer of the model
   on it. Otherwise the run fails. It never continues on the CPU instead.

You need Windows 10 or 11 on x86_64, and NVIDIA driver 528.33 or newer. That is NVIDIA's own minimum for CUDA 12 on Windows
([table 2](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)). Runner does not enforce this
minimum: a driver that is too old can show as a missing device. To run on the CPU on purpose, set `INFERGRADE_ACCELERATOR=cpu`.

## What Is Proven

| | On a Windows machine without a GPU, in CI | On a Windows machine with an NVIDIA card |
|---|---|---|
| Desktop app installs and starts | yes, signed packages | no record |
| Managed llama.cpp installs and answers | yes, the CPU build | no record |
| CUDA build installs and loads its libraries | not tested | no record |
| A benchmark on the card, with upload and result | not possible | no record |

## The Older Preflight

An earlier, separate path let you point Runner at a CUDA build of your own. It is still in the code, and its messages can
mislead:

- It names another build, **b10217**. That one was reviewed as files only and was never offered for download. It has nothing
  to do with b13368 above.
- It always answers `blocked` with `full_loop_not_proven`, and says that no managed download exists. Both also appear on a
  machine where the b13368 build is installed and works.
- You meet it in `infergrade export-support` on any machine with an NVIDIA card, in `infergrade doctor --request-file` when
  the file names `cuda` as its accelerator, and in a run whose file names the binary set `llama_cpp_windows_cuda_x86_64`.
  That run is refused. Jobs from the Hub do not name it.

| Code | Means |
|---|---|
| `nvidia_smi_missing`, `nvidia_smi_failed`, `nvidia_smi_timeout` | `nvidia-smi` is not on the `PATH`, failed, or took more than 8 seconds. Repair the NVIDIA driver |
| `no_nvidia_gpu` | `nvidia-smi` lists no card |
| `driver_too_old`, `driver_version_unknown` | The driver is older than the CUDA version needs, or its version cannot be read |
| `insufficient_vram`, `model_too_large` | The card has less memory than was asked for. Use a smaller quantization |
| `artifact_download_failed` | The model file could not be fetched or verified |
| `runtime_binary_missing`, `_not_found`, `_not_executable`, `_mismatch` | No build of your own is named, or it is not usable |
| `runtime_smoke_failed`, `runtime_smoke_timeout` | That build did not answer `--version` within 5 seconds |
| `windows_host_required` | The preflight ran on another system. Ignore it there |
| `fallback_not_allowed` | Always there: a CUDA request never runs on the CPU |
| `full_loop_not_proven` | Always there, until a complete run on real hardware is recorded |
| `candidate_runtime_not_validated`, `candidate_review_not_complete`, `managed_download_not_enabled` | About b10217 only |

## What Would End The Preview

One recorded run on real hardware: install the CUDA build, pair with a Hub, run a current model on the card, upload, read the
result, and export the support file. It would hold for that path only, not for Linux, AMD, Intel or Vulkan.
