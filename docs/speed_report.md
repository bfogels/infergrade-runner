# Speed report (experimental)

How fast does this machine serve one model file? A few minutes, no benchmark question, nothing graded.

```bash
infergrade capability-index speed --model lfm3-1.7b
infergrade capability-index speed --model /models/my-model-Q4_K_M.gguf --sampler temperature=0.6 \
  --sampler-source https://huggingface.co/ORG/MODEL/blob/<40-digit commit>/README.md
```

It writes `speed-report.txt`, `.json` and `.html` to `index-runs/<model>-speed/`. It is a measurement of a setup and says
nothing about what the model can do.

| Line | What it is |
|---|---|
| One at a time, Best at once | [The measurement that an index run makes](capability_index_run.md#the-fastest-number-below-the-ceiling) to choose its number at once. A kept one is used here, and a run uses this one. "Speeds from" says where the two speeds are from |
| Tried | The numbers at once that were compared. Where that was done with a sampler of the measurement's own, its readings only rank the numbers: they are not shown, and the two speeds above are read again with the model's sampler (`ranking` in the JSON, apart from `writing`) |
| First token | The server's own clock for a prompt of 512 and of 8,192 tokens, with nobody waiting before it. Not what a program that asks sees: its own waiting and the way there come on top |
| Reads prompts | The same two prompts, in tokens a second |
| Long context | How fast it writes when each place holds 8,192 tokens already. The long replies of a run are written at about this speed |
| Sampler | The model's own, as a run sends it, and where it was asked to run. It is part of every speed here |
| Thinking | Neither on nor off: the prompts go in without the chat template. Thinking changes how much is written, not how fast |

Every figure is from `timings` in llama-server's answers, so nothing of the network or of Runner is in it. The prompts are the neutral ones
of the measurement at once, repeated to the length. Results are kept in the harness cache (`speed/`) and made again when the machine, the
system version, the model file, the server build or the sampler changes, or with `--measure-again`.

In the JSON each setup has `setup_sha256`. Two reports with the same one measured the same thing: the model file, the server with the libraries beside it, the context, the KV cache,
the sampler and where it was asked to run. The machine is not in it and stands in the report.

On a machine that is busy, or where memory holds only one now, the report has what could be measured and says why the rest is
missing. On NVIDIA cards the command does the same, but nobody has tried it on one yet.

## In an index run

A run's report has a section "Speed" with two figures that are not the same thing, and says which is which:

- **Over the run:** every token of every benchmark over the hours they took. In one queue it also says how much of the time all places were busy.
- **In short bursts before it:** the measurement that chose the number at once. Where there was none, the section says so and why.

A run takes no longer for it. Conversations with a second model are not in it, and a run on several machines has no such section. In the
JSON it is `speed`.

`plan` uses the same measurements to say [how long a run will take](capability_index_run.md#how-plan-estimates-the-time).
