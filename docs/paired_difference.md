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
plans fall short when fewer than about 100 changed items are expected.

## Which function

| Data | Function | Method |
|---|---|---|
| Pass/fail, independent items | `compare` | Tango's score interval for paired proportions |
| Whole BFCL conversations, whole SciCode problems, continuous scores | `compare_groups` | Bootstrap-t over whole groups with a sensitivity check for unseen outcomes |
| The same difference on two machines | `transfer_interval` | Two score intervals added, half the error budget each |

Split the error budget with `family_alpha` when one claim covers several
capabilities or files.

## How often is an answer wrong?

The target is 2.5% for each statement.

**Pass/fail, computed exactly** over 10 to 1,000 items, margins of 3 and 5 points and up to
50% changed items:

| Statement | Truth | Worst | Where |
|---|---|---|---|
| No damage | The loss equals the margin | 3.1% | 20 items. From 100 items on it is 2.6% |
| The loss exceeds the margin | It equals the margin | 5.3% | 134 items, 3 points, 3.8% changed. Above 400 items it is 4.0% |
| Equivalent | The difference equals the margin, either way | 2.6% | 284 items, 5 points |
| Loss detected, or gain detected | No difference | 2.7% each | 48 items |

- **`damage_beyond_margin` misses its target** when few items change, nearly all in one
  direction. Read it as a 5% statement. The error can only be about size: in the worst case there is
  a real loss, and it equals the margin instead of exceeding it. `larger_than_margin` for a
  gain has the same error.
- For 300 items and flips in one direction only, "no damage" is wrong 1.99% of the time.
  The labels in [paired analysis](paired_analysis.md) reach 5.24% in that case, which is
  why they stay out of recommendations.

**Groups, simulated** with 4,000 runs a case, a true loss of 3 points and a 3-point margin.
The simulation error is at most 0.5 points.

| Data | Groups | "No damage" | "Damage" | No interval |
|---|---|---|---|---|
| Scores where 3% of the questions collapse, the rest hardly move | 130 to 500 | 0.0 to 0.9% | 0.5 to 1.1% | 0% |
| The same, with a small gain on all others that hides part of it | 130 to 300 | 0.0 to 0.6% | 0.6 to 1.2% | 0% |
| Scores near 0 or 1 that jump from one end to the other | 130 to 400 | 1.0 to 2.3% | 0.9 to 1.6% | 0% |
| Conversations of 2, 4 or 8 items that change together, 8% gains, 11% losses | 40 / 80 / 160 / 300 | 0.2 / 1.9 / 2.0 / 1.2% | 0.3 / 1.5 / 1.9 / 1.5% | 78 / 5 / 0 / 0% |
| Conversations of 1 to 20 items that change together, 2% gains, 5% losses | 80 / 160 / 300 | 0.0 / 0.1 / 0.7% | 0.0 / 0.2 / 0.6% | 95 / 31 / 0% |
| Two or three draws of each question | 130 / 300 | 1.7 to 2.6 / 1.4 to 1.8% | 1.3 to 1.5 / 1.3 to 1.8% | 0% |

With no true difference, a loss or a gain was detected in at most 2.1% of runs on either side.

- Resampled intervals run narrow, so grouped verdicts use half the error budget.
- With fewer than 10 changed groups there is no interval and the answer is
  unresolved. If only 1% of groups change, that takes about 1,000 groups, so an
  80-problem SciCode panel will often stay unresolved.

## Mistakes these functions cannot see

`compare` takes counts, so it believes what it is told. Each of these is about one question's
answers, or one look at the data, being used more than once. Simulated at 3 points:

| Mistake | Wrong "no damage" (target 2.5%) | Instead |
|---|---|---|
| Three grades of each question counted as three questions | 13 to 15% if they always agree, 5% if they agree half the time | `compare_groups`, one group for each question |
| Choosing the best of 2, 4 or 8 files on a panel, then judging it on the same panel | 5, 10, 18% | New questions, or `family_alpha` over all files that were tried |
| Extending an unresolved panel from 350 to 700 to 1,000 and stopping at the first answer | 5% | Fix the size first. The two plans are for the next, separate panel |

- Several seeds, repeats or models on one panel never add questions. A plain 95% interval on 84
  grades of 28 questions by three models missed the true rate in 11% of simulated cases, not 5%.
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
  "no damage" was then wrong 2.6% of the time. A shift that a whole run shares, such as
  another build or load, is not covered. A shared shift of 1 point (standard deviation) made
  it 7%, and 2 points 17%. Only repeats of the identical setup can show that, and one repeat
  shows it roughly.
- A higher-precision file is a comparator, not the truth. These answers are about the difference in
  graded results. They do not say that either file is good, that the two give the same replies, or
  that a user will notice.
- `check-curve` compares the same questions at two limits. Its `holds` covers those questions only.
  `share_that_could_still_differ` is the upper end of a 95% interval for others like them: 3.7% after 100 questions
  without a difference, more than a 3-point margin.
