# Paired difference (experimental)

`infergrade.paired_difference` answers one question per capability: does a
change, such as a smaller quant, hurt on identical items? Pure functions over
counts and per-item values. It reads no files and feeds no score, recommendation
or Hub surface.

| Verdict | Condition |
|---|---|
| `no_damage_beyond_margin` | The whole interval lies above −margin |
| `damage_beyond_margin` | The whole interval lies below −margin |
| `unresolved` | Everything else |

There is no default margin. Fix it before the run.

**"No damage" is not "equivalent".** It leaves a gain of any size open. Equivalent means
that the whole interval lies between −margin and +margin. The benchmark lane reports
that as `outcome`, and `transfers` is the same test.

- `change_detected` is `gain`, `loss` or null, whatever the margin says. So a loss that
  is certain but may be smaller than the margin reads `unresolved` with `loss`.
- `items_to_clear` says how many items it takes to rule out damage. It is null once the
  verdict is settled.
- `items_for_equivalence` says how many it takes to get both ends of the interval inside
  the margin. It is null once the interval is inside, or wholly beyond the margin on
  either side. A gain and a loss of one size get the same number. `compare` added this field on
  21 December 2026, and every older field keeps its value.

Both hold two plans: if nothing really changed, and if the observed difference is real.
Null can also mean that more items would not explain the result, or could not settle it.

### What the planned sizes deliver

The plans aim at 80%. These are the exact chances if nothing really changed:

| Margin | Changed items | `items_to_clear` | No damage | Equivalent | `items_for_equivalence` | Equivalent |
|---|---|---|---|---|---|---|
| 3 points | 3% | 262 | 67% | 34% | 351 | 63% |
| 3 points | 5% | 437 | 75% | 50% | 584 | 73% |
| 3 points | 10% | 873 | 79% | 57% | 1,168 | 79% |
| 3 points | 20% | 1,745 | 80% | 60% | 2,335 | 80% |
| 5 points | 5% | 157 | 67% | 34% | 211 | 62% |
| 5 points | 10% | 314 | 76% | 53% | 421 | 76% |
| 5 points | 20% | 628 | 80% | 59% | 841 | 79% |

So a panel sized for "no damage" is little better than a coin toss for "equivalent". Both
plans fall short when fewer than about 100 changed items are expected. The comparison's output shows the
exact chance of its own plans in `method_check`.

## Which function

| Data | Function | Method |
|---|---|---|
| Pass/fail, independent items | `compare` | Tango's score interval for paired proportions |
| Whole BFCL conversations, whole SciCode problems, continuous scores | `compare_groups` | Bootstrap-t over whole groups with a sensitivity check for unseen outcomes |
| The same difference on two machines | `transfer_interval` | Two score intervals added, half the error budget each |

Split the error budget with `family_alpha` when one claim covers several
capabilities or files. For several setups on one panel, planned before the runs, see [planned comparison](planned_comparison.md).

## How often is an answer wrong?

Each statement should be wrong at most 2.5% of the time (half of `alpha`). It is not always.
The comparison's output holds the figures for its own number of questions, margin and alpha in
`method_check`, or null and the reason if they were not computed. That is so above 1,000 questions and for
resampled scores. It steps through the share of changed answers in 0.1 points up to 10%, then in 2 points up to 50%.

**Pass/fail, by exact enumeration.** No simulation error. For questions drawn at random from one population. For other
sets see [below](#a-fixed-set-of-questions). The worst cell found on this grid, which
is not a proven maximum: every panel size from 10 to 400 and every tenth from 410 to 1,000, margins
of 3 and 5 points, `alpha` 0.05, and 0.1% (or the margin) to 50% of the answers changed.

| Statement | What is true | Worst | Where |
|---|---|---|---|
| `no_damage_beyond_margin` | The loss equals the margin | 3.05% | 20 items, 5 points, 40% changed |
| `damage_beyond_margin` | The loss equals the margin | 5.28% | 134 items, 3 points, 3.85% changed |
| `equivalent_within_margin` | The difference equals the margin | 2.55% | 284 items, 5 points, 5% changed |
| `loss_detected` | No difference. The same for a gain | 2.68% | 48 items, 5 points, 50% changed |

- **`damage_beyond_margin` is wrong up to twice as often as it should be.** This happens when few
  answers change and nearly all of them are losses. Above 400 items the worst was 4.00%. The error is about
  size: at the margin there is a real loss, and it is called larger than it is. `larger_than_margin`
  for a gain has the same error.
- **Splitting the error budget makes that relatively worse.** With `alpha` 0.05 / 4 the worst was 1.69%
  against 0.625%, and with 0.05 / 8 it was 1.00% against 0.3125%. The other three statements stayed within
  0.06 points of their target there.
- "No damage" from 100 items on reached 2.60%. For 300 items and flips in one direction only it is
  1.99%. The labels in [paired analysis](paired_analysis.md) reach 5.24% in that case, which is
  why they stay out of recommendations.

### A fixed set of questions

The figures above treat every question as a random draw from one large pool. Then all questions have the same chance to change, and the
answer is about that pool. A panel that holds every question of its kind is not such a draw, and its questions can
have very different chances. Then the errors can be larger, even if all questions are independent.

Here some questions always change, each with one chance of a loss, and the rest never do. The expected difference is exactly the
margin, or zero for `loss_detected`. This is the worst case of this one kind, with at most 100 questions that change. Other mixtures can be worse.

| Statement | Fixed set, worst found | Where |
|---|---|---|
| `no_damage_beyond_margin` | 6.01% | 13 items, 5 points, 3 change |
| `damage_beyond_margin` | 10.15% | 134 items, 3 points, 8 change |
| `equivalent_within_margin` | 2.60% | 510 items, 5 points, 96 change |
| `loss_detected` | 6.25% | 1000 items, 5 points, 4 change |

- With 350 items and 3 points it is 2.98% for "no damage" and 3.29% for "damage".
- `loss_detected` reaches 6.25% at every size from 10 to 1,000. Four changed answers that are all losses are enough for it, and four fair coins do that once in 16 times.
- The MMLU-Pro comparison panels are the first questions by a hash, out of a larger pool, so they are close to a random draw. The
  LongBench v2 panel of 88 holds every question that met its limits. It is a fixed set.
- `method_check` in the output does not cover fixed sets. No verdict takes this into account.

**Groups, by simulation.** 4,000 runs a case with 4,000 resamples each, a true loss of 3 points and a 3-point
margin. Ranges are over the group counts shown. The largest standard error is 0.25 points for the two verdicts and 0.8 for
"no interval". Zero events in 4,000 runs still allow a rate of 0.09% (exact 95% interval). These are cases
that we chose, so other data can do worse. The seed is `[20261221, crc32(case name), groups]`.

| Data | Groups | Wrong "no damage" | Wrong "damage" | No interval |
|---|---|---|---|---|
| Scores where 3% of the questions collapse, the rest hardly move | 130 to 500 | 0.0 to 0.9% | 0.5 to 1.1% | 0% |
| The same, with a small gain on all others that hides part of it | 130 to 300 | 0.0 to 0.6% | 0.6 to 1.2% | 0% |
| Scores near 0 or 1 that jump from one end to the other | 130 to 400 | 1.0 to 2.3% | 0.9 to 1.6% | 0% |
| Conversations of 2, 4 or 8 items that change together, 8% gains, 11% losses | 40 / 80 / 160 / 300 | 0.2 / 1.9 / 2.0 / 1.2% | 0.3 / 1.5 / 1.9 / 1.5% | 78 / 5 / 0 / 0% |
| Conversations of 1 to 20 items that change together, 2% gains, 5% losses | 80 / 160 / 300 | 0.0 / 0.1 / 0.7% | 0.0 / 0.2 / 0.6% | 95 / 31 / 0.4% |
| The same lengths, but only the longest lose | 80 to 300 | 0% | 0% | 100% |
| Two or three draws of each question | 130 / 300 | 1.7 to 2.6 / 1.4 to 1.8% | 1.3 to 1.5 / 1.3 to 1.8% | 0.1% at most |

The highest rate, 2.57% with three draws, has a standard error of 0.25, so it does not differ from 2.5%. With no true
difference, a loss was detected in at most 2.0% of runs and a gain in at most 2.1%.

- Resampled intervals run narrow, so grouped verdicts use half the error budget.
- With fewer than 10 changed groups there is no interval and the answer is
  unresolved. If only 1% of groups change, that takes about 1,000 groups, so an
  80-problem SciCode panel will often stay unresolved.

### Reproduce these figures

Synthetic data only. The script needs numpy and does its own statistics, so the module is not checked against itself.
It prints the number of draws, the standard error and an exact 95% interval beside every simulated rate.

```bash
python3 scripts/study_paired_difference.py exact
python3 scripts/study_paired_difference.py fixed
python3 scripts/study_paired_difference.py misuse
python3 scripts/study_paired_difference.py grouped --runs 4000
```

## Mistakes these functions cannot see

`compare` takes counts, so it believes what it is told. Each of these uses one question's
answers, or one look at the data, more than once. The figure is how often "no damage" is said at 3 points
when the loss is 3 points. Simulated ones have their standard error behind them.

| Mistake | Wrong "no damage" | Instead |
|---|---|---|
| Three grades of each question counted as three questions, 20% changed | Exact, if the three always agree: 14.6% with 28 questions, 13.0% with 350. If each keeps the question's change half the time: 5.5% and 5.6% (0.16, 20,000 draws) | `compare_groups`, one group for each question |
| Choosing the best of 2, 4 or 8 files on 1,000 questions, then judging it on the same ones | 5.0% (0.10), 9.5% (0.13), 18.2% (0.17), 50,000 draws | New questions: 2.5%, exact. Or `family_alpha` over all files that were tried: 2.4% (0.07) |
| Extending an unresolved panel from 350 to 700 to 1,000 and stopping at the first answer | 5.15% (0.05, 200,000 draws) | Fix the size first: 2.4%, exact. The two plans are for the next, separate panel |

- The files in the second row are independent. Files compared with one shared comparator are not, so
  their figures will differ.
- Several seeds, repeats or models on one panel never add questions. A plain 95% interval on 84
  grades of 28 questions by three models missed the true rate in 10.3% (0.22) of 20,000 draws, not 5%.
- The benchmark lane pairs by question id, resamples whole questions when there are several
  seeds, and refuses to pool different models.
- It cannot see how a file was chosen or whether a panel was extended.

## Sensitivity to groups missing from the sample

A rare reversal can change even the sign. Suppose each paired score difference
is +0.0099 or +0.0101 with probability 0.495 each, and −0.99 with probability
0.01. The true mean is zero. In 12 independent draws the probability of seeing
six of each small gain and no reversal is about 20%. Resampling those 12 alone
suggests an improvement. A minimum panel size for clearing a margin leaves
that directional claim unguarded.

For bounded differences from −1 to +1, `compare_groups` widens the interval
before making any call. An outcome affecting a fraction p of independent
groups has probability (1 − p)ⁿ of being absent from n groups. Set that
probability to the grouped per-tail budget (the caller's alpha divided by
four). Mix that fraction of missed groups into the observed distribution,
first with every item lost and then with every item gained. Give each missed
group as many items as the largest observed group. The reported interval
must include both resulting means and the original bootstrap interval.

At alpha 0.05 with equally sized groups and a sample mean of zero, the extra
range alone reaches about ±30.6 points at 12 groups and ±3.31 at 130. So a
panel with no change on average needs at least 144 groups to clear three points.
Additional draws on the same questions cannot shrink that range. The
existing 125-group minimum for clearing a three-point margin on fractional
changes still applies even if the observed difference is positive.

This is a sensitivity check for a single missed group type. It cannot
guarantee coverage under arbitrary mixtures, dependence across questions
or unseen groups larger than the observed maximum. The confidence field
gives the nominal level. Direct calls to `clustered_interval` for descriptive
scores still return the original bootstrap interval.

## Limits

- Clearing a 3-point margin takes at least 125 items when none flips, and about 870
  at a 10% flip rate. Showing equivalence takes 125 and about 1,170. The 28 to 46 item panels cannot clear it unless the change
  helped. They can only show a large loss.
- `transfer_interval` assumes nothing about how the two machines are related, because
  rare opposite changes may not show in any panel. The price is width. Showing that a
  3-point comparison transfers, 80% of the time when it truly does, takes about 2,300
  items at a 5% flip rate and 4,400 at 10% if the machines are independent. It takes fewer
  if the same items flip on both, and at least 330 if nothing flips.
- One draw of each file covers the choice of items and independent chance in each answer:
  "no damage" is then wrong 2.5% of the time (exact, 1,000 questions). A shift that a whole run shares, such as
  another build or load, is not covered. With a shared shift of 1 point (standard deviation) it was
  7.0%, with 2 points 16.3% (standard errors 0.18 and 0.26, 20,000 draws). Only repeats of the identical
  setup can show that, and one repeat shows it roughly.
- A higher-precision file is a comparator, not the truth. These answers are about the difference in
  graded results. They do not say that either file is good, that the two give the same replies, or
  that a user will notice.
- `check-curve` compares the same questions at two limits. Its `holds_at_the_shorter_limit` covers those questions at that one limit only.
  `beyond_these_questions` gives the upper end of a 95% Wilson interval for others like them: 3.7% after 100 questions
  without a difference, more than a 3-point margin. It counts every question once. It takes them as
  independent, so shared sources or subjects, or anything that affected a whole run, can make the real limit higher.
