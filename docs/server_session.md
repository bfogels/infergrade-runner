# Server session: one command for the two-GPU server (experimental)

The server's work is one command after `git pull`. What it runs is a list in the repository,
`runtime/server_session/queue.json`, so the list can change without anything being typed differently.
Nothing is uploaded.

## At the server

Inside tmux, so that a dropped connection stops nothing (`tmux new -s infergrade` once, later
`tmux attach -t infergrade`):

```bash
git -C ~/infergrade-4090/runner-index pull --ff-only
python3 ~/infergrade-4090/runner-index/scripts/server_session.py
```

No checkout there yet? The [index run's guide](capability_index_run.md#on-the-two-gpu-linux-server) has the
`git clone` line.

**What you will see**

1. `Checks`: the Python for the benchmark tools, the cards and the driver, Docker, a sandbox for the programs
   that LiveCodeBench tests, free disk, tmux, and whether another model server is running. Each line is `ok`, `note` or `STOP`, with the fix under it. All of them
   come at once. With a `STOP` nothing starts and nothing is changed: fix it and type the command again.
2. Each step, as `[2/4] standard-pair · index-batch`, and under it what the step's own script prints.
3. After every step, and at the end, the **text to paste back**: everything between the two lines of
   `========`, and one line that names the bundle.
4. A last line: the session is complete, or what is not done and what the same command will do about it.

If a `STOP` says that the benchmark tools need Python 3.11 to 3.13 (stock Ubuntu 22.04 has 3.10), install one
beside the system's and name it. Every step gets it:

```bash
python3 ~/infergrade-4090/runner-index/scripts/server_session.py --python /usr/bin/python3.12
```

**Stop and continue.** Ctrl-C once. The running step saves what it has finished, which can take a minute, and
the last line is `Stopped.` Pressing it again changes nothing. The same command continues: after
Ctrl-C, a lost terminal, a reboot or a new `git pull`. A finished step is never run again.

A step that failed does not end the session. The steps that do not wait for it still run, and the text to
paste back shows the end of its log. The next call tries it once more. After a second failure it is left
alone until `--retry-failed`. A step never starts while a step it waits for is failed or stopped, and a step
that is done stays done, whatever becomes of the steps before it.

If the disk fills up, the session says so and ends, with the running step stopped in order. Free some disk
and type the command again. A bundle that cannot be written does not end it: the text to paste back says so.

**How long.** Nobody knows yet for the whole of today's index, `candidate.9`: no run of it has finished. What
has been measured, on rented machines, with one fixed reply limit each:

| What | Machine | Time |
|---|---|---|
| The quick tier of the earlier index, `candidate.4`, for the 4B model | one RTX 3090 | 110 minutes of benchmark time |
| GPQA Diamond's 50 questions, the first benchmark of today's quick tier, for the 4B model | one RTX 4090 | 24 minutes |
| The same 50 questions for a 35B model | two RTX 3090 | about 26 minutes |
| MMLU-Pro's 200 questions, of which today's quick tier asks 50, for a small model | a rented card, not recorded which | under half an hour |

Today's quick tier also asks IFBench and LiveCodeBench, and comes to about 78 minutes for the 4B model on an RTX 4090,
an estimate and not measured. The standard tier asks two to three times as many questions of each, counts tau2 retail, and shows OpenAI
MRCR besides. Reply limits now escalate for most benchmarks: a reply that ran out is asked again with twice the
limit, so a run's time depends on how long the model thinks, and the times above are no forecast of it. With several
at once, which is the default on these cards, a reply to a re-ask is another draw, and each row
of the report says so. The quick run's own report projects the hours of the other tiers from what it measured, and
that line is in the text to paste back. The first queue asks no extension: Terminal-Bench is asked by hand, with
`--extension`, for a model whose coding score makes it worth a day.

**From another terminal**

```bash
python3 ~/infergrade-4090/runner-index/scripts/server_session.py status     # done, running, failed, left
python3 ~/infergrade-4090/runner-index/scripts/server_session.py plan       # what would run; changes nothing
python3 ~/infergrade-4090/runner-index/scripts/server_session.py summary    # the text to paste back, again
```

`plan` also prints each script's own estimate, the downloads, and the disk needed against what is free.

**What to send back.** Paste the text between the two `========` lines. It is also in
`~/infergrade-4090/session/summary.txt`. For each step it holds the lines of the step's own report that carry
the result, as the report has them:

- an index run: the index with its interval, the line that says whether it is verified, its categories, and
  the table of benchmarks, which gives for each one the score, the share of replies that reached an answer
  (`answered`) and the share that the reply limit cut off (`ran out`);
- a comparison: what it says about the runs, and one verdict line for each pair;
- setup effects and a reply-budget ladder: the result sentence of each variant or benchmark;
- a speed grid: its table;
- a step that failed or was stopped: the end of its log, of the last try alone.

For more than that there is one file:

```
~/infergrade-4090/session/session-bundle.tar.gz
```

It holds every report (text, JSON and page), the state, the text to paste back, the queue as it was read, and
each step's log. It holds no model file, no server, no benchmark tools, and nothing from the `private`
folders, where the questions, the replies and the servers' logs are. `--with-private` on `run` or `summary`
writes `session-bundle-with-private.tar.gz` with those too. Both files can be read by your account alone.
Carry one off the server by whatever means you have.

## One folder

Everything is in `~/infergrade-4090/session/` (`--folder` names another):

| | |
|---|---|
| `files/` | Model files and the pinned server, shared by all steps, so nothing is fetched twice. A model file that is already on the server can be moved or linked into it before the first run |
| `steps/<step>-<8 digits>/` | One step's own folder: its runs and reports |
| `logs/<step>-<8 digits>.log` | What the step's script printed, every try |
| `state.json` | Where every step stands |
| `summary.txt`, `session-bundle.tar.gz` | What comes back |

The eight digits are from a digest of the step's definition. A step that was changed in the queue runs again
in a new folder, and the old folder stays. The benchmark tools are not here: they are in
`~/.cache/infergrade/harness`, as for every run.

## Writing the queue

```json
{"version": 1, "session": "first-index-session", "note": "One line about the session.",
 "steps": [
  {"id": "quick-4b", "kind": "index", "args": {"model": "spark-x2.6-4b", "tier": "quick", "cards": "0"}},
  {"id": "standard-pair", "kind": "index-batch", "args": {"models": ["spark-x2.6-4b", "minicpm5-15b-a2.5b"], "tier": "standard"}},
  {"id": "compare-standard", "kind": "compare", "args": {"runs": ["standard-pair"]}},
  {"id": "speed-4b", "kind": "speed-grid", "needs": ["quick-4b"], "args": {"model": "spark-x2.6-4b", "cards": "0"}}
 ]}
```

A step has an `id`, a `kind`, `args`, and if wanted `needs` (ids of steps that must be done first) and a
`note`. Steps run in the order of the file, each after what it waits for.

| Kind | Runs | Arguments |
|---|---|---|
| `index` | [`capability_index.py run`](capability_index_run.md) | `model`, `tier`, `components`, `cards`, `slots`, `seed`, `hours`, `reply_limits`, `share_machine`, `tool_use_diagnostic`, `bfcl_single_turn`, `automation_bench`, `terminal_bench`, `terminal_bench_turns` |
| `index-batch` | `capability_index_batch.py`: several models, one on each card where they fit | `models`, `tier`, `components`, `slots`, `reply_limits`, `tool_use_diagnostic`, `bfcl_single_turn`, `automation_bench`, `terminal_bench`, `one_at_a_time` |
| `compare` | `capability_index.py compare` | `runs`: ids of `index` and `index-batch` steps |
| `setup-effects` | [`setup_effects.py run`](setup_effects.md) | `reference`, `variants`, `kv_cache`, `reference_label`, `panels`, `reply_limit`, `slots`, `hours`, `cards`, `margin` |
| `speed-grid` | [`speed_grid.py run`](speed_grid.md) | `model`, `quick`, `contexts`, `parallel`, `reply_tokens`, `cards`, `cpu`, `memory_gb`, `share_machine`, `try_all`, `retry_failed`, `cell_minutes`, `request_seconds` |
| `reply-budget` | [`reply_budget.py run`](reply_budget.md): the same questions under several reply limits | `model`, `panels`, `limits`, `slots`, `seed`, `hours`, `cards` |
| `fetch` | A download into `files/`, checked against its sha256 and size | `url`, `sha256`, `bytes`, `name` |

- **Arguments are the scripts' own options**, with `_` for `-`. Lists are JSON lists
  (`"components": ["ifbench", "gpqa_diamond"]`), switches are `true`, and `reply_limits` is
  `{"ifbench": 32768}`.
- **A benchmark that runs only on request** comes with its own argument, as with the script's own option:
  `"automation_bench": 12` (or 30 or 102), `"bfcl_single_turn": true`, `"tool_use_diagnostic": true` for BFCL
  multi-turn, `"terminal_bench": "sample_12"`. With `components`, name it there too (`automation_bench`,
  `bfcl_single`, `bfcl`, `terminal_bench`): the script wants both, and the queue is refused if they disagree.
  `components` takes only what the step's tier asks, and these.
- **A model** is a listed model's name. For another file, `index` and `reply-budget` take
  `{"file": ..., "sampler": {"temperature": 0.6, "top_p": 0.95}, "sampler_source": "https://huggingface.co/ORG/MODEL/blob/<commit>/README.md", "label": ...}`
  and `speed-grid` takes `{"file": ..., "label": ...}`.
- **A file** is a plain `.gguf` name in `files/`, or `{"url": ..., "sha256": ..., "bytes": ...}` (and a `name`
  if the link does not end in one), which is fetched and checked before the step runs. A link is
  `https://huggingface.co/ORG/REPO/resolve/REVISION/FILE`. A `/blob/` link is refused: it is a web page about
  the file. A step that names a file that a `fetch` step brings waits for that step.
- **A comparison** waits for its runs to have ended, not to be complete: a run without a full index is
  compared on what it has. It can name runs of different tiers, which are compared on the questions that both
  asked. When a run it compared has run again, the comparison runs again, and until then the earlier one is
  not shown as if it stood. A comparison that refuses leaves no file of an earlier try.
- **A ladder** names one panel for each benchmark, such as `"panels": ["gpqa-diamond-50-v1"]`, and if wanted
  its `limits`. A panel whose items are many replies, such as tau2 retail's, has no ladder and is refused.
- **`needs` says when a step may start.** It starts once every step it names is done. A step that is done
  already is not run again because a step it needed was changed in the queue.
- **Two models at once** go through `index-batch`. It gives the first model the lowest free card, so two
  models that each fit one card get cards 0 and 1 in the order listed.

**What a queue cannot do.** It comes from a repository, so it is checked before anything runs, and every
problem is said at once. A kind that is not in the table is refused. So is an argument that is not in the
table, and with it everything that would choose a program or a place: a command, a Python, a server binary,
an output folder. A file name with a folder in it, a link to another host, and a value that starts with a
dash are refused. A note is one line of plain text: a control character in it is refused, because notes are
printed on your terminal. The Python for the tools is named at the terminal, never in the queue.

## What it is not

- It adds no measurement. Each step is the script named above, called as its own guide describes, and a
  report means what that guide says.
- It runs one step at a time. Only `index-batch` runs two models side by side.
- `setup-effects` and `speed-grid` have no option for a Python. With `--python`, every script is started
  with that Python, which is where they look first.
- The checks before a session go by the index's definition of the checkout: a benchmark that the step's
  script would refuse is said there, before anything runs.
- The disk figures in `plan` are rough: the files' own sizes, and guesses for the tools and the replies.

Exit status: 0 when every step is done, 3 when stopped, 2 otherwise.

**Not verified:** no session has run on the server yet, and no whole run of `candidate.9` has finished
anywhere. The tests replace every script with a stand-in.
