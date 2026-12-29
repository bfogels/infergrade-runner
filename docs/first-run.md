# First run

Get one result, first on your own and then with the Hub. [Install](install.md) Runner first.

## 1. Is the machine ready?

```bash
infergrade doctor --execution-mode local_native
```

It checks llama.cpp, disk space and the GPU, and runs nothing. If something is missing, see
[troubleshooting](troubleshooting.md).

## 2. Find a model file

```bash
infergrade models list
```

This looks in the folders of Hugging Face, LM Studio and Ollama. Add `--folder /path/to/models` for others. Nothing is
uploaded. For a first run take a small GGUF file. To make one from a Safetensors checkpoint, see
[converting](#convert-a-checkpoint).

## 3. Run

```bash
infergrade benchmark-local \
  --model-file /absolute/path/model.gguf \
  --llama-cpp-cli-path /absolute/path/llama-cli \
  --llama-cpp-server-path /absolute/path/llama-server \
  --use-case general_assistant --tier canary
```

This needs no account, downloads no model and uploads nothing.

| `--use-case` | Asks |
|---|---|
| `general_assistant` | IFEval, compositional instructions, chat memory |
| `agentic_coding` | Static repair. Benchmarks that run code need the container path |
| `reasoning` | Exact answers |

Each also times a short chat. `--tier canary` is a quick check, and `--tier standard` asks more.

In the desktop app, choose a file under **Models** and start a private benchmark.

## 4. Read the result

The run's folder is under `private-runs/` in Runner's configuration folder. `infergrade private-history` lists the runs.

| File | Holds |
|---|---|
| `report.md` | The report to read |
| `summary.json`, `results/` | The same for programs |
| `manifest.json`, `validation.json` | What the bundle holds, and whether it is complete |
| `artifacts/` | Replies, logs and scoring files. They stay on this machine |

- A failed, skipped or partial check is shown as that and never as a zero.
- **There may be no headline score.** A quick check does not ask everything that a score needs, and the report says what is
  missing.
- The score belongs to this file, this engine, these settings and this machine.
  [Methodology](methodology.md) says what you may conclude.

## 5. Run from the Hub

```bash
infergrade pair --start
```

Open the link, approve the machine, choose a model and this machine on the Hub, and queue the run. Runner executes it here
and uploads the result. [Hub jobs](hub-jobs.md) says what is sent.

## Test a server that already runs

```bash
infergrade discover-runtimes
infergrade --all observe-runtime
```

This asks 5, 20 or 40 fixed reasoning questions of a server on this machine, such as Ollama, LM Studio, llama-server, vLLM or
TGI. If it offers several models, name one with `--model-id`. A tiny format check comes first, and a failure stops the run.

It is a quick local check. Runner cannot see which file or build the server uses, so the result never counts as a normal one
and compares with none. It holds no address, prompt or reply. None right is a reason to look at the setup, not a verdict on
the model.

## Convert a checkpoint

Use the converter of a llama.cpp checkout that you trust, with its Python requirements installed:

```bash
infergrade models list --converter /path/to/llama.cpp/convert_hf_to_gguf.py    # which ones it supports
infergrade models convert \
  --folder /path/to/checkpoint \
  --converter /path/to/llama.cpp/convert_hf_to_gguf.py \
  --output /path/to/converted/model-f16.gguf
```

The result is F16 unless you add `--outtype bf16` or `--outtype f32`, so it needs much more disk and memory than a 4-bit
file. Existing files are never replaced. A receipt beside the output says what was converted with what. A finished
conversion does not show that the model loads or answers well.

## Limit downloads

```bash
infergrade cache --status
infergrade cache --limit-gb 50                  # 25, 50, 100, 200 or none
infergrade cache --limit-gb 25 --trim-oldest    # also remove the oldest that are not marked as kept
```

The limit counts only what Runner downloaded, and nothing is removed unless you ask.

## Next

- [Benchmarks](benchmarks.md): what else can be asked
- [Capability index](capability-index.md): one number for a model file
- [Comparing setups](comparing-setups.md): is Q4 worse than Q8?
- [Speed and capacity](speed-and-capacity.md): how fast, and what fits
