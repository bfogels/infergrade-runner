# Runtimes and GPUs

Runner installs a pinned, checksum-verified llama.cpp build for the machine that it runs on, or uses one that you have. It
never installs, upgrades or switches one silently.

## Which accelerator is used

1. `INFERGRADE_ACCELERATOR=cuda|vulkan|metal|cpu`, if set.
2. NVIDIA (`nvidia-smi` is there): CUDA.
3. Apple Silicon: Metal.
4. An AMD GPU, or a separate Intel Arc GPU: Vulkan. Integrated Intel graphics stay on the CPU, which is usually faster here.
5. Otherwise: CPU.

A GPU run never silently becomes a CPU run. If no build fits or no device is found, setup stops with the reason.

## Builds

llama.cpp v1.2.0 (b13368). Runner takes the first entry in `runtime/llama_cpp_native_releases.json` that fits the machine.

| Platform | Build | Needs |
|---|---|---|
| macOS, Apple Silicon | Upstream Metal | |
| macOS, Intel, CPU | Upstream v1.1.1 (b12977), the last with an Intel Mac build | |
| Windows x86_64, NVIDIA | Upstream CUDA 12.4 | Windows 10 or 11, a current driver |
| Windows x86_64, AMD or Intel Arc | Upstream Vulkan | Windows 10 or 11, the vendor's driver |
| Linux x86_64, NVIDIA | InferGrade's portable CUDA 12.8 build | glibc 2.28: Ubuntu 20.04+, Debian 10+, RHEL, Rocky or Alma 8+, Amazon Linux 2023, Fedora, Arch |
| The same, fallback | Upstream CUDA 12.8 | glibc 2.38 and GLIBCXX 3.4.32: Ubuntu 24.04+, Debian 13 |
| Linux x86_64, AMD or Intel Arc | Upstream Vulkan | glibc 2.34: Ubuntu 22.04+, Debian 12+, Fedora 36+, Arch, not RHEL 9. `libvulkan1`, and `mesa-vulkan-drivers` or the vendor's |
| Linux x86_64, CPU | Portable glibc 2.28 build, then upstream | |
| Linux aarch64, CPU | Upstream | GPU builds, such as for DGX Spark or Jetson, are not managed yet |

NVIDIA's minimum driver for a CUDA 12 build is **528.33 on Windows** and **525.60.13 on Linux**
([table 2](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)). R570 or newer is
recommended. Runner does not enforce these minimums. `nvidia-smi` shows your version.

**What this table does not show.** Builds are checked for loading on machines without a GPU. That is no proof of a completed
benchmark on a given card. [Windows with NVIDIA](#windows-with-nvidia) is a preview. vLLM runs in a container on Linux
with NVIDIA cards, for [speed](speed-and-capacity.md#vllm) and [public benchmarks](../runtime/public_harness/README.md#vllm)
only.

## Install or select

```bash
infergrade install-runtime --runtime llama.cpp              # the plan; changes nothing
infergrade install-runtime --runtime llama.cpp --execute    # install the pinned build
infergrade install-runtime --runtime llama.cpp --select-existing \
  --llama-cpp-cli-path /path/to/llama-cli \
  --llama-cpp-server-path /path/to/llama-server             # use your own
```

The desktop app and `infergrade-runner runtime list|status|install|rollback` do the same.
[Below](#how-a-build-is-checked) is what is verified and what a result records.

**Which binary a run uses**, the first that is set:

1. a path on the command line or in the desktop app;
2. the selected runtime;
3. a path in the run configuration, such as `runtime.llama_cpp_cli_path`;
4. `INFERGRADE_LLAMA_CPP_CLI`, `INFERGRADE_LLAMA_CPP_SERVER` and `INFERGRADE_LLAMA_CPP_PERPLEXITY`;
5. `llama-cli`, `llama-server` and `llama-perplexity` on the `PATH`.

A container run uses `ghcr.io/bfogels/infergrade-llama-cpp:<runner-version>`.

## Compatibility

A llama.cpp build opens only the model architectures that existed when it was made. Before the first question, a native run
loads the exact file with the selected `llama-server`. If that fails, the run ends there with the server's own error. For a
newer architecture, select a newer build of your own.

Without explicit backend flags, a build that supports it gets `--fit on`, which chooses how much of the model goes to the
GPU. The context stays as requested.

## Choose NVIDIA cards

```bash
infergrade gpu-choice status --json
infergrade gpu-choice select --cuda-device GPU-<full UUID>
infergrade gpu-choice reset
```

Repeat `--cuda-device` to split a model across cards, in that order. The desktop app has the same choice in Settings. A single
run can name its cards with the same option, and a job from the Hub can carry its own choice.

- If a chosen card is missing or changed, the run stops. No other card is used in its place.
- Every chosen card must hold part of the model, or the run fails.
- A change does not affect a run in progress. A job that was queued with another choice asks you to queue it again.
- Several cards share the layers in proportion to their memory. That is what Runner asks for. The log shows what happened.
- Card UUIDs stay on this machine. The Hub sees model names and memory sizes.
- `--device CUDA0,CUDA1` in the backend flags works too. Those numbers depend on the environment and name no physical card.

## Windows with NVIDIA

**Preview.** Runner installs the CUDA build in the table above, b13368, and never passes off a CPU run as a GPU run. No
complete benchmark on a real Windows machine with an NVIDIA card is recorded yet, so whether it works there, and how fast,
is unproven.

- The build is chosen when `nvidia-smi` is on the `PATH`. Runner downloads it and NVIDIA's CUDA libraries, about 390 MB each,
  from llama.cpp's GitHub release when you choose **Make ready** in the desktop app, or start listening while no llama.cpp is
  set up.
- Before use, both files must match their pinned size and SHA-256, and all four programs must start.
- Before listening, the build must find a CUDA device. During a benchmark, its log must show layers of the model on one. If
  not, the run fails.
- Runner does not enforce the minimum driver. One below 528.33 can show as a missing device.
- **Tested in CI, without a GPU:** the signed app installs and starts, and the managed CPU build installs and answers. **Not
  tested:** that the CUDA build loads on Windows, and everything that needs a card.

`infergrade export-support` still carries an older check that always answers `blocked`, also where the build works.
[What its codes mean](troubleshooting.md#windows-with-nvidia-blocked).

## How a build is checked

- **Downloaded:** size and SHA-256 must match the pin, the archive may write only inside its folder, and every program must
  answer `--version`. The digests are the ones that upstream or InferGrade published. They are no signature by llama.cpp.
- **Stored** under `~/.cache/infergrade/runtimes/llama.cpp/builds/<build id>/`. The id is made from the content, so other
  files are another build and none is overwritten.
- **Locked for a run:** a run fixes its build before it starts and checks every file again at the end. A changed or missing
  file fails the run. A resumed run keeps its build, whatever you have selected since.
- **Recorded:** the result holds the build id, the digests of the programs, and where the build came from, without a path. For
  a build of your own it can vouch only for the files' digests, not for their origin.
- **Reported when old:** `infergrade-runner runtime status` says so. Nothing is downloaded or switched. `runtime rollback`
  selects an earlier build.

### The signed catalog

A few models need a special build. Runner can install a reviewed one between releases, from a catalog that it checks first:

- Four signed files (root, timestamp, snapshot, targets) must verify against the root key set inside Runner, be in date, and
  not be older than the ones it has seen. Runner uses a complete set or none.
- You agree to one build by its id. There is no general consent, and your selection does not change by itself.
- An out-of-date catalog installs nothing new, and builds that are there keep working, also offline. A revoked build cannot
  start a new run. Choose another.
- The signature is InferGrade's statement about a build. It does not make upstream's file signed by upstream.
