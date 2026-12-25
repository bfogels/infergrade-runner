# Is a benchmark fit to be a component of a capability index? (experimental)

Draft rules, and a command that holds finished benchmark runs against them. The rules are
written down before any confirmation result exists, so that no result can bend them.

**These rules are older than the index's definition files, and are not what the index run counts.** What a run
counts is `runtime/capability_index/capability-index-v1.0-candidate.11.json`
([the index is a definition file](capability_index_run.md#the-index-is-a-definition-file)). The table below is this
rules file's own list and differs from it: in `candidate.11`, Terminal-Bench is the extension, reported beside the
index and never in it; OpenAI MRCR is shown and not counted; BBEH mini and SciCode are shown in the full tier;
GPQA Diamond, LiveCodeBench v6 and tau2 retail are counted and are not in these rules; and the panels are the
definition's batches. This command also refuses a run whose reply limits escalated, as the index's runs of
`candidate.6` and later do by default: hold it against runs with one fixed limit (`--reply-limit`).

**This is a draft.** Nothing is frozen. Components are judged and shown one by one. There is no
combined number and no automatic winner. Results are private working evidence, and
"insufficient evidence" is the normal answer.

**Left for later.** Ranking safety has to be shown on fresh decisions before automation, so
before anything names a winner by itself. It does not hold back a component here. Added value and
a combined number wait for a benchmark outside the components.

The rules are data: `runtime/index_components/capability-index-v1.json`. Every threshold has a
reason and a source, every open question a recommendation and an empty decision, and the file
carries its own digest. An edit without a new digest is refused. Once reviewed, a decision that
differs from what the rules do is refused too. Six questions (reply limits, the MRCR panel, the
SciCode protocol, the floor without answer choices, IFBench claims and Runner versions) have
free-text decisions that settle no rule: the code does not check that anyone follows them.
A component whose benchmark the lane marks as a diagnostic, such as BFCL multi-turn or
SuperGPQA, is refused unless the rules call it a diagnostic too.

| Component | Category | Status | Planned panel | Can be run today |
|---|---|---|---|---|
| Terminal-Bench 2.1 | Coding | Headline | 30 or 89 tasks, open | By `agent-tasks`, whose reports are not read here yet |
| SciCode | Coding | Candidate | 65 problems | No |
| BBEH mini | Reasoning and knowledge | Headline | 460 questions | Yes, all 460 (`bbeh-mini-460-v1`). The rules do not name this panel yet |
| MMLU-Pro | Reasoning and knowledge | Headline | 1,000 questions | Yes |
| MRCR | Context and instructions | Candidate | Open | [Every length bin up to 128K](mrcr.md), one at a time. None is chosen |
| IFBench | Context and instructions | Headline | 300 questions | Yes, all 300 (`ifbench-300-v1`). The rules do not name this panel yet |
| BFCL multi-turn, SuperGPQA, IFStruct | | Diagnostic | | Shown, never counted |

A candidate is measured like a headline component, but no claim may rest on it. Nothing covers
tool use. The planned weights are recorded in the file and not used.

## Use it

```bash
infergrade index-components rules
infergrade index-components report --evidence evidence.json --registry registry.json --output report.json
```

`evidence.json` names the setups, one folder, and the decisions to settle:

```json
{
  "evidence_version": "infergrade.index_evidence.experimental_v1", "purpose": "pilot",
  "setups": [{"setup": "ash-q8", "family": "Ash", "checkpoint": "Ash-4B", "quant": "Q8_0",
              "strong": false, "gpus": 1, "model_sha256": "<sha256>"}],
  "runs_under": "runs",
  "decisions": [["ash-q8", "ash-q4"]]
}
```

**Runs are found, not listed.** Every `public-benchmark` run under the folder is either used or
named with the reason it was not. That includes unfinished runs, copies, runs without a valid
regrade, runs of a model that is not listed, and panels with kept-back questions. A listed setup
without a run is named as missing. Finished runs at another panel or reply limit than the one
shown are listed per component under "not shown". A run that somebody removed from the folder beforehand cannot
be found in a pilot. A confirmation finds the gap, because its runs are planned.

`registry.json` says which model families are for the pilot and which are kept back:

```json
{
  "registry_version": "infergrade.index_registry.experimental_v1",
  "families": [{"family": "Ash", "use": "pilot", "checkpoints": [{"checkpoint": "Ash-4B", "strong": false}]},
               {"family": "Cedar", "use": "confirmation", "checkpoints": [{"checkpoint": "Cedar-30B", "strong": true}]}]
}
```

A run belongs to a setup by the digest of its model file, not by its label. Thinking on and off
are reported apart, and every number carries its panel, its mode and its reply limit. A run that
sent no thinking switch (`default_v1`) is named as not counted: these rules do not say yet how many
seeds it needs or what two models must share, so keep such runs in another folder. Per
component the report shows:

- **Scores** of each setup with their interval, seeds, and cut-off replies. With several seeds
  the earliest run of each counts, and questions are resampled whole.
- **Decisions.** For each pair: gained, lost, the interval, and which setup it favours, if any.
  An answer that changes with the treatment of cut-off replies favours none.
- **How often it changes a decision,** which means that it settles a pair as no other component
  does. Whether that was right is said only if a larger panel of other questions can tell.
  Otherwise it counts as "cannot tell". Such a check shows that a call was not luck. It does not
  show that the benchmark measures anything useful.
- **Cost:** GPU-hours, tokens and answer time, repeats included. A missing value stays missing.
- **Overlap** with each other component: same call, opposite call, only one of them.
- **The three gates,** with warnings about what already looks bad.

## The gates

A gate passes or fails only when the whole field has run the planned panel: eight checkpoints
from four families, two of them strong (27B or more), with three seeds each when thinking is on,
and no listed or planned setup missing. Before that the answer is insufficient evidence.

| Gate | Passes if |
|---|---|
| Integrity | Every run found is complete, regraded identically and free of unexplained extra replies. IFBench also needs its authors' scorer to agree. |
| Response budget | At most 5% of each setup's replies are cut off. Above that, every setup is asked again with twice the room, on the whole panel or on at least 100 questions that the rules name beforehand. No score may move by more than 2 points and no order may change. Never above 10%. |
| Headroom and separation | At least one listed pair from two families is told apart, beyond the run-to-run noise and with the error rate split over all listed pairs. |

**Flags.** If both strongest models are above 90%, or half of the field sits within 5 points of
chance, the component is flagged for a person to look at. A flag does not fail the gate.

## Confirmation

1. The owner reviews the draft and decides every open question.
2. `index-components record --registry … --plan …` writes down the digests of the rules, the
   registry and the plan. It also records each resolved panel definition's digest for the
   planned components, including pilot exclusions and named reruns. The main panel must match
   the reviewed benchmark and question count. Opening evidence and judging a confirmation
   both require matching panel digests. An older record without them cannot certify a
   confirmation. Earlier openings still count as seen.
   **It refuses a draft.** The plan names every setup, run, decision and
   claim, and the total error rate of 5% is divided by the number of claims. A claim that could
   not succeed even if nothing changed is refused.
3. `index-components open … --kind family --name Cedar --why …` logs that a kept-back family is
   used from now on. `--kind questions` does the same for kept-back questions, even if only a named rerun uses them.
4. A run that started before its opening is not counted, and the report says so.

**Records and openings share one log per machine** (`index-openings.jsonl` in Runner's output
folder). A new record is refused with "ALREADY SEEN, NOT FRESH" if it needs anything that an
earlier record has opened, also if the family has a new name but the same checkpoints or model
files. Each line holds the digest of the one before, so edits show. Nothing protects against
deleting the log or moving to another machine, and another `INFERGRADE_RUNNER_OUTPUT_ROOT` gives
an empty log, so keep a copy. The code also
cannot stop someone from starting a model early. It only refuses to count the run.

```json
{
  "plan_version": "infergrade.index_plan.experimental_v1", "setups": ["as above"],
  "runs": [{"component": "mmlu_pro", "setup": "cedar-q8", "seeds": [1, 2, 3], "repeats": 1}],
  "decisions": [["cedar-q8", "cedar-q4"], ["cedar-q8", "cedar-q2"]],
  "claims": [{"component": "mmlu_pro", "reference": "cedar-q8", "candidate": "cedar-q4",
              "says": "no_loss_beyond_margin", "control": "cedar-q2"}]
}
```

`repeats` are further runs of the first seed. A run that the plan does not name is listed and not
used, except one with more room for replies, which the response budget gate may ask for.

A claim says `no_loss_beyond_margin` or `detects_difference`. The plain result stays visible as
`as_graded`. The `result` can be weaker, and `because` says why:

- **Missing and refused runs.** If a planned run of the setups involved is missing, or one was
  found and could not be counted, the claim stays `unresolved`.
- **Cut-off replies.** The comparison is worked out three times, as `public-benchmark compare`
  does: as graded, and with every cut-off reply counted as lost and as won. If the answers
  differ, the result is `depends_on_the_reply_limit`.
- **The control.** "No loss" names a very low-bit file of the same model beforehand. Unless that
  file shows a loss on the same questions and by the same rules, the panel may be too blunt.
- **Improvements** of another file of one model need questions that were all kept back.

Other results are `refuted`, `withheld` and `not_run`. Each claim says how many of its questions
were kept back, apart from the model family being new: a new model on questions the pilot has
seen is only half a fresh test. A claim is about the named files on these questions and does not
admit the component, so the component's own standing is shown beside it.

## What the gates can and cannot see

Invented models answer 300 invented questions, judged by the real gate code
(`scripts/simulate_index_gates.py`, 300 repetitions). Integrity and response budget pass
throughout.

| Invented component, 8 models | Meets the rules | Does not | Flagged |
|---|---|---|---|
| Measures the skill it is meant to measure | 100% | 0% | 0% |
| Coin flips, the same chance for every model | 0.3% | 99.7% | 0% |
| Almost everything is right | 60.3% | 39.7% | 100% |
| Almost everything is wrong | 3.7% | 96.3% | 100% |
| Exactly the skill that another component measures | 100% | 0% | 0% |
| A stable trait that has nothing to do with the skill | 100% | 0% | 0% |

- **Noise is kept out.** With fewer than eight models the answer is always insufficient evidence.
- **A copy and an irrelevant trait meet these rules every time.** Both tell models apart
  reliably, and that is all that is asked here. Overlap hints at a copy. Only a benchmark outside
  the components can expose an irrelevant one. Meeting these rules therefore means "fit to be
  shown", not "measures something worth weighing".
- **A ceiling or floor is always flagged.** At a ceiling, some pair of models is often still told apart.

The invented abilities are assumptions, so read the directions and not the decimals.

## Not done

- Agent tasks and SciCode cannot be read yet, so they always report insufficient evidence.
- The 300-question IFBench and 460-question BBEH mini panels are not pinned, no MRCR panel is
  chosen, and no component has its questions for a second run with more room named.
- A new panel counts as kept back until the rules list it as seen in the pilot.

Intervals are those of [paired difference](paired_difference.md). They cover the choice of
questions. Run-to-run noise is covered only as far as repeats and seeds show it.

## Private component workflow in the source checkout

From the Runner root, list current coverage and all unresolved decisions, then
send one component plan to the Hub CLI. Use a Hub Python with API dependencies.

```sh
export PYTHONPATH=python/runner-core/src
python3 -m infergrade public-benchmark component
python3 -m infergrade public-benchmark component --panel ifbench-all-pilot-v1 > plan.json
```

The new command has three local panels, and the length bins of [MRCR](mrcr.md). It never starts a queue job.

| Panel | Saved result input | Interpretation |
|---|---|---|
| ifbench-all-pilot-v1 | Native cell with matching --setups and --packet-a | Spark Q4, seed 1, reference_v1. Draft primary is loose. Strict is also reported. Both require per-item agreement with fresh EvalScope and the authors. |
| mmlu-pro-compare-1000-v1 | Existing managed reference_v1 run and its matching rescore.json | Inspect replay only. Subject balance and final panel choice remain open. |
| bbeh-mini-46-v1 | Same as MMLU-Pro | Screen only. No independently pinned ordered 460-item panel in this checkout. |

Add `--output DIRECTORY` to inspect an existing result. For IFBench use the
original setup file, Packet A and prepared local environment. Inspection never
asks a model or reruns graders. A pending or disagreed regrade yields no score.
Adding `--advance` requests one IFBench attempt through Runner, currently
refused before local asset access. The legacy public-benchmark run and rescore
paths are unchanged. No conversion of the separate server pilot folder.
Use the new Hub component command on the resulting JSON bundle.

The draft still has nine entries and no tool-use component. Terminal-Bench needs
the task count, panel and run policy. SciCode needs a protocol and test image.
MRCR needs a choice of [lengths and needle counts](mrcr.md#open-decisions). BFCL multi-turn, SuperGPQA and IFStruct
remain diagnostic. The catalog reads the draft each time, including the open
reply limits, seeds, reruns and statistical decisions. No combined score.
The Packet A verifier lives in Runner core. The desktop resource map must also include the index draft, Inspect lock and both Inspect panels.

### First Spark preview recovery after exit

Leave the live process alone. Preserve the original folder including hidden files,
private wire records, native logs, server logs, checkpoint and ledger. Use a
separate frozen private copy after the wrapper exits. The following read-only
command requires the original Packet A archive and an independent copy of the
pinned raw dataset, not the staged canonical rows.

```sh
python3 -m infergrade public-benchmark recover-prefix --frozen COPY \
  --packet-a ARCHIVE --dataset IFBench_test.jsonl
```

This handles the first cell from 5dde1ca1 only. Exit 0 reports a closed partial
prefix, 3 reports an outstanding request without its reply, and 2 means the
files did not reconcile. A body alone cannot prove a timeout or absence of a
generation. Do not replace that draw. A protocol review flag means the recorded
prefix needs further checking before reuse. The result counts matching saved
answers, never awards a score, and never runs a model or grader. The hashes
check consistency of an unsigned copy, not authenticity or the live machine.

**Additional time is disabled.** Add `--propose-extra-seconds N` for a
read-only projection. A null proposal means no clean continuation. The command
cannot spend time or write a reservation. The internal continuation gate
always refuses and is replaced only in synthetic tests. A live coordinator
would need a single stable private reservation directory shared by all workers.
Removing or changing that directory defeats local single-use accounting.
A future continuation needs explicit
approval of a positive number of extra seconds bound to this exact evidence
digest, the original plan, and one new private destination. Keep a single
durable reservation per parent in a separate coordinator ledger. Atomically
consume it before launch, refusing duplicate, ambiguous, unclosed, changed or
protocol-flagged histories. Keep all original charges, even overshoot. Maximum
cumulative seconds would be 14,400 plus the approved increment. Subtract every
charged second and reserve the original 45-second cleanup margin. Require more
than 60 seconds left before launch. Keep the original three-attempt ceiling.
Record elapsed wall and assigned GPU seconds cumulatively. No reset on failure.

Reuse only the reconciled predictions in original order, then start at the first
unasked row with the same pinned model, runtime, GPU, sampler, seed, one slot,
context, per-call and token limits. At 54 clean replies this leaves 246 possible
draws. Recheck every carried answer and prior grade, charge startup and failed
attempts, and require both upstream regrades after 300. Report the extended
budget separately from any fixed-budget result. No parallel split of this cell.

For future authorized Linux runs, keep the Runner parent in a persistent
supervisor session independent of SSH, with private file-backed output and
no automatic restart. Detached child processes alone cannot preserve a lost
parent. The native relay now saves private wire-progress.json after each
completed exchange before delivery to the harness. Its hash chain starts
at the reservation and covers the current attempt's wire files in order.
The saved count includes carried answers. It can lead native predictions.
Its timer excludes startup and is a lower bound only. Keep the full budget
encumbered on unclosed attempts. Never use the marker to authorize replay.
This does not change historical preview folders.
