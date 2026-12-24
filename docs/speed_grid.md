# Speed grid (experimental)

Answers one question about a machine:

> How fast does this machine run this model file, and what fits: how long a context, for how
> many requests at once?

```bash
python3 scripts/speed_grid.py plan --model spark-x2.6-4b          # what would be measured; starts nothing
python3 scripts/speed_grid.py run  --model spark-x2.6-4b          # the grid
python3 scripts/speed_grid.py run  --model spark-x2.6-4b --quick  # a smaller one, in minutes
```

`--model` is one of the [index run's](capability_index_run.md) listed models, or the path of a GGUF
file. The first run downloads the pinned llama-server, the model and about a gigabyte of pinned
tools. Nothing is uploaded. The same command again continues a stopped run.

## What it does

The grid is context length by requests in parallel. Each cell starts its own pinned llama-server
with that context for each of that many requests, and times it with
[endpoint-performance](endpoint_performance.md): unmodified NVIDIA AIPerf, plain greedy sampling,
thinking off, replies of up to 256 tokens. The prompts are that lane's own:

| Context of a cell | What is sent |
|---|---|
| under 4,096 | `short-chat-30-v1`: short prompts, which fill no context |
| 4,096 and up | the `contract-chat` workload of the largest window that fits: whole contracts that fill 4K, 8K, 16K or 32K |

A context above 32K is loaded in full and asked with the 32K contracts. No public workload here is longer.

| Machine | Contexts | At once | With `--quick` |
|---|---|---|---|
| NVIDIA cards | 8,192, 32,768 and the model's limit | 1, 2, 4, 8 | 8,192 and 32,768; 1 and 4 |
| Apple GPU | 8,192, 32,768 and the model's limit | 1, 2, 4 | 8,192; 1 and 2 |
| Processor only | 4,096 and 8,192 | 1, 2 | 4,096; 1 and 2 |

`--contexts 8192,32768,limit` and `--parallel 1,2,4,8` choose others. `limit` is the context the
file says the model was trained for. A later call with more of either adds cells to the same folder.

**Cells that cannot fit are not loaded.** Before anything starts, [context_capacity](context_capacity.md)
estimates each cell's memory from the file's header, against the memory of the chosen cards (or of the
machine). A cell whose lowest estimate is already too large is skipped, and so is every cell larger
than one that ran out of memory. `--try-all` loads them anyway. The report names the policy that sized
the context cache: one cache with the full context for every layer, or, for a file whose header marks
some layers as sliding-window (Spark-X2.6, Muse Glimmer 1.5), the two caches llama.cpp keeps for it. On
the first GPU run of Spark-X2.6-4B that second estimate was the server's own figure for the context
cache in all eight cells that loaded, and it rules out the one that did not. For a layout that was not
checked against llama.cpp the estimator still gives no estimate and says why; then nothing is ruled
out beforehand. A run folder keeps for each cell what the estimate said when the cell was loaded, so
cells measured before a file had an estimate stay `no estimate` in its report.

## On the server with two cards

```bash
python3 scripts/speed_grid.py run  --model spark-x2.6-4b --cards 0 --quick     # a few minutes: does it work here?
python3 scripts/speed_grid.py run  --model spark-x2.6-4b --cards 0             # one card
python3 scripts/speed_grid.py run  --model spark-x2.6-4b --cards 0,1           # the same model split across both
python3 scripts/speed_grid.py run  --model ornith-1.5-35b-a3b --cards 0,1      # a model that needs both
python3 scripts/speed_grid.py run  --model /models/my-model.gguf --cards 1 --contexts 8192,65536 --parallel 1,4,16
```

Each choice of cards gets its own folder, `speed-runs/<model>-cards-0` and so on, with
`speed-grid-report.txt`, `.json` and `.html`. Cards are numbered as `nvidia-smi` numbers them.
Models and the server are kept in `speed-runs/files`. To use the ones an index run has already
fetched, add `--files index-runs/files` to every command.
Run one grid at a time: a second model server on the machine makes the times worthless. If one must run
beside other work, `--share-machine` starts anyway and the report says that its times are no evidence.

## Reading the table

| Column | Meaning |
|---|---|
| `context`, `at once` | Tokens each request may use, and how many requests run in parallel. The server holds context x at once |
| `fits` | `yes`: the server loaded and confirmed this context for this many requests. `NO`: it ran out of memory. `-`: not loaded |
| `estimate said` | context_capacity's verdict and its range for this cell: `fits` (even the high end is inside the memory), `may fit`, `does not fit`, or `no estimate` |
| `first token`, `(p95)` | Time from sending a request to its first token: the median and the 95th percentile over every request |
| `tok/s one` | Reply tokens per second that one request gets while it writes, the median over requests |
| `tok/s all` | All reply tokens over the time the whole load took, reading included. This is what the machine delivers at that load |
| `full context read` | The context divided by the measured reading rate. Below the table: how many tokens a request never read before had, and how long it took to its first token |
| `requests` | Answered of sent. Unanswered ones are named below the table |

Below the table, "The memory estimate against what happened" sets the estimate beside what the server's
log says it allocated and, on NVIDIA cards, beside the peak that `nvidia-smi` read.

A cell without a number has its reason in words: `did not fit` with the server's own last line, `not
tried`, or why the run stopped. `--retry-failed` asks such cells again.

## What it does not say

- **Nothing about capability.** Nothing is graded. How good the answers are is the
  [capability index](capability_index_run.md), a property of the model file, not of this machine.
- **The numbers hold for this machine, this server build, this model file and this load.** Another
  quant, another llama.cpp, longer replies or thinking switched on give other numbers.
- **One run of each cell.** Two close cells or two close setups are not told apart by it. Repeat first.
- **Not evidence when the report says so.** A run on the processor (`--cpu`, or a machine without a
  GPU), a run beside another model server, a busy machine, or a card that another program used: the
  report opens with `NOT SPEED EVIDENCE` and the reasons. The path worked; the times say little.
- **`fits` means it loaded and answered this load.** It does not promise room for longer replies,
  and with two cards the estimate treats their memory as one pool, which it is not.
- **A reading time is that of requests that fill most of the window**, projected to the whole
  context at the same rate.

Exit status: 0 when every cell is measured, did not fit or was not tried; 2 when a cell ended
without a number for another reason, or the machine stayed busy; 3 when stopped.

The run is rehearsed on a Linux processor by `.github/workflows/speed-grid-rehearsal.yml`. No NVIDIA
card has run it yet.
