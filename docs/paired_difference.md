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

- `change_detected` is `gain`, `loss` or null, whatever the margin says. So a loss that
  is certain but may be smaller than the margin reads `unresolved` with `loss`.
- `items_to_clear` gives two plans for an unresolved result: if nothing really
  changed, and if the observed difference is real. These are planning estimates for 80%
  power, optimistic below about 3% flips. Null means more items would not explain the
  result, or could not clear the margin.

## Which function

| Data | Function | Method |
|---|---|---|
| Pass/fail, independent items | `compare` | Tango's score interval for paired proportions |
| Whole BFCL conversations, whole SciCode problems, continuous scores | `compare_groups` | Bootstrap-t over whole groups with a sensitivity check for unseen outcomes |
| The same difference on two machines | `transfer_interval` | Two score intervals added, half the error budget each |

Split the error budget with `family_alpha` when one claim covers several
capabilities or files.

## How often is "no damage" wrong?

If the true loss equals the margin, it should appear at most 2.5% of the time.

**Pass/fail, computed exactly.** About 2.6% at worst over 100 to 1,000 items,
margins of 3 and 5 points and flip rates up to 30%. Below 100 items it can reach
about 3%. For 300 items and flips in one direction only it is 1.99%. The labels in
[paired analysis](paired_analysis.md) reach 5.24% in that case, which is why they
stay out of recommendations.

**Groups, simulated** with a 3-point margin before the additional sensitivity check below.

| Groups | Data | Wrong | No interval | Runs |
|---|---|---|---|---|
| 40 | Items flip together, 10% gains, 13% losses | 1.2% | 55% | 900 |
| 80 | Together, 8% gains, 11% losses | 2.2% | 5% | 800 |
| 200 | Together, 8% gains, 11% losses | 2.8% | 0% | 500 |
| 40 | Items flip separately, 5% gains, 8% losses | 1.9% | 0% | 800 |

- Resampled intervals run narrow, so grouped verdicts use half the error budget.
  Without that, the second and third rows were 3.9% and 4.9%. A reviewer's wider scan of
  about 60 cases found at most about 2.2% on either side.
- With fewer than 10 changed groups there is no interval and the answer is
  unresolved. If only 1% of groups change, that takes about 1,000 groups, so an
  80-problem SciCode panel will often stay unresolved.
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
range alone reaches about ±30.6 points at 12 groups and ±3.31 at 130.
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
  at a 10% flip rate. The 28 to 46 item panels cannot clear it unless the change
  helped. They can only show a large loss.
- `transfer_interval` assumes nothing about how the two machines are related, because
  rare opposite changes may not show in any panel. The price is width. Showing that a
  3-point comparison transfers, 80% of the time when it truly does, takes about 2,300
  items at a 5% flip rate and 4,400 at 10% if the machines are independent. It takes fewer
  if the same items flip on both, and at least 330 if nothing flips.
- These intervals cover item sampling only. They say nothing about run-to-run noise,
  which needs a repeat of the identical setup.
