# Which benchmarks may enter a capability index (experimental)

Draft rules, and a command that holds finished benchmark runs against them. The rules are
written down before any confirmation result exists, so that no result can bend them.

**This is a draft.** Nothing is frozen, no index exists, and the command prints no combined
score. Its results are private working evidence. "Insufficient evidence" is the normal answer.

The rules are data: `runtime/index_components/capability-index-v1.json`. Every threshold there
has a reason and a source, every open point has a recommendation and an empty decision, and the
file carries its own digest. An edit without a new digest is refused.

## The components

| Component | Category | Weight | Planned panel | Can be run today |
|---|---|---|---|---|
| Terminal-Bench 2.1 | Coding | 12.5% | 30 or 89 tasks, open | By `agent-tasks`, whose reports are not read here yet |
| SciCode | Coding | 12.5% | 65 problems | No |
| BBEH mini | Reasoning and knowledge | 12.5% | 460 questions | 46-question screen only |
| MMLU-Pro | Reasoning and knowledge | 12.5% | 1,000 questions | Yes |
| MRCR | Context and instructions | 12.5% | Open | 12-question screen only |
| IFBench | Context and instructions | 12.5% | 300 questions | 30-question screen only |
| None | Tool use | 25%, uncovered | | |
| BFCL multi-turn, SuperGPQA, IFStruct | | 0, diagnostic | | Shown, never counted |

The weights are the planned ones and a candidate only. The uncovered quarter is shown as a gap.

## Use it

```bash
infergrade index-components rules
infergrade index-components report --evidence evidence.json --registry registry.json --output report.json
```

`evidence.json` lists the setups, the folders of finished and regraded `public-benchmark` runs,
and the decisions to settle, as pairs of reference and candidate:

```json
{
  "evidence_version": "infergrade.index_evidence.experimental_v1", "purpose": "pilot",
  "setups": [{"setup": "ash-q8", "family": "Ash", "checkpoint": "Ash-4B", "quant": "Q8_0",
              "strong": false, "gpus": 1, "model_sha256": "<sha256>"}],
  "runs": ["runs/ash-q8-mmlu"],
  "decisions": [["ash-q8", "ash-q4"]]
}
```

`registry.json` says which model families are for the pilot and which are kept back:

```json
{
  "registry_version": "infergrade.index_registry.experimental_v1",
  "families": [{"family": "Ash", "use": "pilot", "checkpoints": [{"checkpoint": "Ash-4B", "strong": false}]},
               {"family": "Cedar", "use": "confirmation", "checkpoints": [{"checkpoint": "Cedar-30B", "strong": true}]}]
}
```

A run belongs to a setup by the digest of its model file, not by its label. A run that cannot be
counted is named with the reason. Thinking on and thinking off are reported apart, and every
number carries its panel, its mode and its reply limit.

For each component the report shows:

- **Decisions.** For each pair: gained, lost, the interval, and which setup it favours, if any.
  An answer that changes with the treatment of cut-off replies favours none.
- **How often it changes a decision,** which means that it settles a pair as no other component
  does. Whether that was right is said only if a larger panel of other questions can tell.
  Otherwise it counts as "cannot tell".
- **Cost:** GPU-hours, tokens and answer time of the runs used. A missing value stays missing.
- **Overlap** with each other component: same call, opposite call, only one of them.
- **The five gates** below, and warnings about what already looks bad.

## The gates

A gate passes or fails only when the whole field has run the planned panel: at least eight
checkpoints from four families, two of them strong (27B or more). Before that, the answer is
insufficient evidence, whatever the numbers show. One failed gate keeps a component out.

| Gate | Passes if |
|---|---|
| Integrity | Every listed run is complete, regraded identically and free of unexplained extra replies. IFBench also needs its authors' scorer to agree. |
| Response budget | At most 5% of each setup's replies are cut off. Above that, every setup is asked again with twice the room, and no score may move by more than 2 points and no order may change. Never above 10%. |
| Headroom and separation | The two best are not both above 90%, fewer than half sit within 5 points of chance, and at least one listed pair from two families is told apart, beyond the difference of an identical repeat and with the error rate split over all listed pairs. |
| Added value | On independent decisions, the index agrees with an outside benchmark of the same category more often with the component than without it. |
| Ranking safety | It settles at least half of the listed decisions between models, and with 95% confidence fewer than one in ten of its calls are wrong. |

Decisions that share a model are not independent: eight models give 28 pairs, but only four that
share none. The last two gates count only those four.

**The composite** is withheld unless the rules are reviewed and recorded, the runs are
confirmation runs, every component passes every gate, every setup has every component, and the
index itself settles outside decisions better than each component alone. A missing component is
never zero, never estimated and never skipped.

## Confirmation

1. The owner reviews the draft and decides every open point.
2. `index-components record --registry … --plan … --ledger …` writes down the digests of the
   rules, the registry and the plan. **It refuses a draft.** The plan names every setup, decision
   and claim, and the total error rate of 5% is divided by the number of claims. A claim that
   could not succeed even if nothing changed is refused.
3. `index-components open … --kind family --name Cedar --why …` logs that a kept-back family is
   used from now on. `--kind questions` does the same for a benchmark's kept-back questions.
   Without a matching record it is refused. Each log line holds the digest of the one before.
4. Runs that started before their opening, and every pilot model, are refused as confirmation.

The code cannot stop someone from starting a model early. It makes such a run worthless as
confirmation. The log shows edits; it does not prevent someone from replacing the whole folder,
so keep a copy of the record elsewhere.

```json
{
  "plan_version": "infergrade.index_plan.experimental_v1", "setups": ["as above"],
  "decisions": [["cedar-q8", "cedar-q4"], ["cedar-q8", "cedar-q2"]],
  "claims": [{"component": "mmlu_pro", "reference": "cedar-q8", "candidate": "cedar-q4",
              "says": "no_loss_beyond_margin", "control": "cedar-q2"}]
}
```

A claim says `no_loss_beyond_margin` or `detects_difference`. The plain result stays visible as
`as_graded`. The `result` can be weaker, and `because` says why:

- **Cut-off replies.** The comparison is worked out three times, as `public-benchmark compare`
  does: as graded, and with every cut-off reply counted as lost and as won. If the answers
  differ, the result is `depends_on_the_reply_limit`.
- **The control.** "No loss" names a very low-bit file of the same model beforehand. Unless that
  file shows a loss on the same questions and by the same rules, the panel may be too blunt, and
  the claim is `unresolved`.
- **Improvements** of another file of one model need questions that were all kept back.
- **Refused runs** of the same benchmark leave the claim `unresolved`.

Other results are `refuted`, `withheld` and `not_run`. Each claim says how many of its questions
were kept back. That is separate from the model family being new: a new model on questions the
pilot has seen is only half a fresh test. A claim is about the named files on these questions. It
does not admit the component, so the component's own standing is shown beside it.

## How the gates behave

Invented models with invented answers, judged by the real gate code. The component under test
is the second one of its category.

| Component under test | Models | Headroom and separation, pass / fail | Added value, pass / fail | Ranking safety, pass / fail | Let in | Kept out | Insufficient |
|---|---|---|---|---|---|---|---|
| Good: a skill its neighbour lacks | 8 | 100% / 0% | 0% / 0% | 0% / 1% | 0% | 1% | 99% |
| Good: a skill its neighbour lacks | 120 | 72% / 28% | 3% / 1% | 28% / 0% | 1% | 29% | 70% |
| Pure noise: the same odds for every model | 8 | 1% / 99% | 0% / 0% | 0% / 100% | 0% | 100% | 0% |
| Pure noise: the same odds for every model | 120 | 0% / 100% | 0% / 2% | 0% / 100% | 0% | 100% | 0% |
| A stable trait that has nothing to do with the task | 8 | 100% / 0.3% | 0% / 0% | 0% / 45% | 0% | 45% | 55% |
| A stable trait that has nothing to do with the task | 120 | 46% / 54% | 0% / 16% | 0% / 100% | 0% | 100% | 0% |
| A copy of its neighbour's skill, new questions | 8 | 100% / 0% | 0% / 0% | 0% / 1.3% | 0% | 1.3% | 99% |
| A copy of its neighbour's skill, new questions | 120 | 69% / 31% | 0% / 0% | 21% / 0% | 0% | 31% | 69% |
| At its ceiling: almost all right | 8 | 0% / 100% | 0% / 0% | 0% / 84% | 0% | 100% | 0% |
| At its ceiling: almost all right | 120 | 0% / 100% | 0% / 4% | 0% / 100% | 0% | 100% | 0% |

300 repetitions with 8 models, 100 with 120, where each model is in one decision only. Made with
`scripts/simulate_index_gates.py`. Integrity and response budget pass in all of them.

What this shows:

- **No useless component was let in,** and with eight models nothing was.
- **With eight models the only honest answers are "kept out" and "insufficient evidence".**
  Four independent decisions cannot show that calls are safe or that a component adds value.
- **The gates rarely let a good component in either:** 1% of the time with 120 models. It changed
  about 5% of the decisions there, two thirds of them for the better. Showing that takes
  about 1,300 independent decisions.
- **The ceiling rule wrongly keeps a good component out in 28% of the large fields.** The two best
  of 120 models score above 90% more often than the two best of eight.
- **A larger panel of the same benchmark is not enough.** If the unrelated trait is checked on
  more of its own questions (`--own-questions`), it passes ranking safety 99% of the time. Checked
  on an outside benchmark, it never does. More questions show that a call was not luck. They
  cannot show that the benchmark measures anything useful.

The invented abilities are assumptions, so read the directions and not the decimals. The open
questions in the rules file say what should be decided because of this.

## Statistics

Intervals for one component are those of [paired difference](paired_difference.md). Two things
are new, and both are checked in `test_index_components`:

- **The index's interval** adds the components' intervals, each side with its own width (Zou and
  Donner, 2008). In 1,500 simulated comparisons it missed as often as it should on each side.
- **The bound on wrong calls** is the exact one-sided binomial bound. With no error it takes 29
  independent decisions to get below 10%.

They cover the choice of questions and of decisions. They do not cover run-to-run noise. If a
setup has several runs, the first one counts and the others only show the noise.

## Not done

- Agent tasks and SciCode cannot be read yet, so those two components always report
  insufficient evidence.
- No outside benchmark is named, so the added value gate cannot pass for any component.
- The 300-question IFBench, 460-question BBEH mini and MRCR panels are not pinned.
- Which decisions were listed before the runs is proven only in a confirmation, by the record.
