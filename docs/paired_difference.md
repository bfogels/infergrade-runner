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
  changed, and if the observed difference is real. Null means more items would not
  explain the result, or could not clear the margin.

## Which function

| Data | Function | Method |
|---|---|---|
| Pass/fail, independent items | `compare` | Tango's score interval for paired proportions |
| Whole BFCL conversations, whole SciCode problems, continuous scores | `compare_groups` | Bootstrap-t over whole groups |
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

**Groups, simulated** with a 3-point margin.

| Groups | Data | Wrong | No interval | Runs |
|---|---|---|---|---|
| 40 | Items flip together, 10% gains, 13% losses | 1.2% | 55% | 900 |
| 80 | Together, 8% gains, 11% losses | 2.2% | 5% | 800 |
| 200 | Together, 8% gains, 11% losses | 2.8% | 0% | 500 |
| 40 | Items flip separately, 5% gains, 8% losses | 1.9% | 0% | 800 |
| 80 | Continuous, 5% of items collapse by 0.6 | 1.8% | 0% | 800 |
| 30 | Continuous, 5% of items collapse by 0.6 | **22.5%** | 0% | 800 |

- Resampled intervals run narrow, so grouped verdicts use half the error budget.
  Without that, the second and third rows were 3.9% and 4.9%.
- With fewer than 10 changed groups there is no interval and the answer is
  unresolved. Resampling would often miss one kind of change altogether.
- **Do not use it for continuous scores with few groups.** If a rare collapse is
  possible, as in long-context recall, plan for at least 80.

## Limits

- Clearing a 3-point margin takes at least 125 items when none flips, and about 870
  at a 10% flip rate. The 28 to 46 item panels cannot clear it unless the change
  helped. They can only show a large loss.
- `transfer_interval` assumes nothing about how the two machines are related, because
  rare opposite changes may not show in any panel. The price is width. Showing that a
  3-point comparison transfers takes about 350 items if nothing flips on either machine,
  1,200 at a 5% flip rate and 2,300 at 10%.
- These intervals cover item sampling only. They say nothing about run-to-run noise,
  which needs a repeat of the identical setup.
