# Troubleshooting

Start with `infergrade doctor`. It checks this machine without running a benchmark.

## Pairing

| You see | Do this |
|---|---|
| `pair_code_not_found` | Copy the code again, or request a new one |
| `pair_code_expired`, `pair_code_redeemed` | Request a new code |
| A network or TLS error | Check the connection and the Hub's address, then try again |
| The machine is paired but the Hub refuses it | The pairing was revoked or belongs to another account. Run `infergrade unpair`, then `infergrade pair` |

Never put a pairing code or token on a command line, in an issue or in a screenshot. Use the browser link or
`--pair-code-stdin`. `--pair-code <value>` still works and warns, because the value lands in your shell history.

## llama.cpp

| You see | Do this |
|---|---|
| No runtime, or one that fails its check | `infergrade install-runtime --runtime llama.cpp` shows the plan. Add `--execute` to install |
| You want to use your own build | `infergrade install-runtime --runtime llama.cpp --select-existing --llama-cpp-cli-path /path/llama-cli --llama-cpp-server-path /path/llama-server` |
| Unknown model architecture | Your build is older than the model. [Use a newer one](runtimes.md#compatibility) |
| No GPU build fits, or no device is found | See [which systems are supported](runtimes.md#builds). `INFERGRADE_ACCELERATOR=cpu` runs on the processor on purpose |
| Out of memory while loading | Use a smaller quantization or a shorter context. [What fits](speed-and-capacity.md#what-fits) estimates it first |
| A selected NVIDIA card is missing or changed | `infergrade gpu-choice status --json`, then [select again](runtimes.md#choose-nvidia-cards) |

### Windows with NVIDIA: "blocked"

The support export, and `infergrade doctor --request-file` for a file that names `cuda`, include an older check of this
machine. It always says `blocked`, and it speaks of the build b10217, which was reviewed and never offered. The build that
Runner installs is [another one](runtimes.md#windows-with-nvidia). These codes are worth reading:

| Code | Means |
|---|---|
| `nvidia_smi_missing`, `nvidia_smi_failed`, `nvidia_smi_timeout` | `nvidia-smi` is not on the `PATH`, failed, or took more than 8 seconds. Repair the NVIDIA driver |
| `no_nvidia_gpu` | `nvidia-smi` lists no card |
| `driver_too_old`, `driver_version_unknown` | Install a current driver |
| `insufficient_vram`, `model_too_large` | Use a smaller quantization |
| `artifact_download_failed` | The model file could not be fetched or verified |

`fallback_not_allowed` and `full_loop_not_proven` are always there. `runtime_binary_*`, `runtime_smoke_*`,
`candidate_*` and `managed_download_not_enabled` are about a build that you would have named yourself, or about b10217.
`windows_host_required` only says that this is not Windows.

## Runs

| You see | Do this |
|---|---|
| The command ends with status 75 | Another benchmark is running on this machine. Try again when it has ended |
| Listening, but no job is taken | Check that the job is queued for this machine, that `infergrade admission status` is not paused, and that no other benchmark runs |
| No headline score | Something that the score needs was not asked or did not finish. The report names it |
| Many empty or cut-off replies | The reply limit may be too small for a model that thinks. See [the reply limit](comparing-setups.md#the-reply-limit) |
| The run was interrupted | Give the same command again. The experimental tools say in their output how to continue |

## Uploads

Keep the run's folder and do not edit ids in it. Restart `infergrade start`, and it retries from the saved files. In the
desktop app, use **Retry upload**.

A paired machine can only upload runs that the Hub queued for it. `infergrade upload-bundle` needs a separate service
token, so repeating it does not help.

## The Mac app "is damaged"

Delete it and download it again from [the release page](https://github.com/bfogels/infergrade-runner/releases/latest). Do
not work around Gatekeeper.

## Ask for help

```bash
infergrade export-support --run-dir runs/example --output support_export.json
```

It holds the state of the machine, the runtime and the run, and leaves out tokens, codes, signed links, prompts and
replies. Read it before you attach it to an issue.
