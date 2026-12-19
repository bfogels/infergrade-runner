# Paired difference (experimental)

`infergrade.paired_difference` answers one question per capability: does a
change, such as a smaller quant, hurt on identical items? Pure functions over
counts. It reads no files and feeds no score, recommendation or Hub surface.

| Verdict | Condition |
|---|---|
| `no_damage_beyond_margin` | The whole interval lies above −margin |
| `damage_detected` | Not the above, and the whole interval lies below zero |
| `unresolved` | Everything else, with an estimate of the items that would settle it |

There is no default margin. Fix it before the run. `detects_change` separately
says whether the interval excludes zero, so a small real loss inside the margin
stays visible.

## Which interval

| Data | Function | Method |
|---|---|---|
| Pass/fail, independent items | `score_interval` | Tango's score interval for paired proportions |
| Whole BFCL conversations, whole SciCode problems, continuous MRCR scores | `clustered_interval` | Bootstrap-t over whole groups, at least 10 |
| The same difference on two machines | `transfer_interval` | Two score intervals combined (MOVER) |

Split the error budget with `family_alpha` when one claim covers several
capabilities or files.

## Calibration

**Pass/fail, computed exactly.** If the true loss equals the margin, "no damage"
should appear at most 2.5% of the time. Over 100 to 1,000 items, margins of 3 and
5 points and flip rates up to 30%, the worst case was 2.56%. For 300 items and
flips in one direction only, it was 1.99%. The labels in
[paired analysis](paired_analysis.md) reach 5.24% in that case, which is why they
stay out of recommendations.

**Groups, simulated,** 1,500 runs each. Target: 5% of intervals miss the truth.

| Groups | Data | Missed |
|---|---|---|
| 20 | Continuous, 1 to 6 items each | 6.0% |
| 40 | Continuous, 2 to 8 each | 5.9% |
| 100 | Continuous, 2 to 8 each | 4.9% |
| 80 | Sparse flips, 2 to 8 each | 5.1% |
| 200 | Sparse flips, 2 to 8 each | 6.1% |

So grouped intervals run slightly narrow. Treat a result that only just clears
the margin as unresolved.

**Transfer.** The combination assumes the two machines are independent. Shared
items normally make them agree more, so the interval is then wider than needed.

## Limits

- Margins of 3 points need about 870 items at a 10% flip rate. The 28 to 46 item
  panels cannot support any verdict.
- If every group changed by the same amount, the spread cannot be estimated and
  the function refuses.
- These intervals cover item sampling only. They say nothing about run-to-run
  noise, which needs a repeat of the identical setup.
