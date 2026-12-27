# Paired lab analysis (experimental)

Status: experimental lab tooling. Not part of the Runner contract, not wired to
any top-level CLI command, not used by released scores, weights or the Hub.

`infergrade.paired_analysis` compares two stored per-item result sets on the
same item panel, protocol and scorer, for example two quantizations of one
model answering the same multiple-choice panel. It is a set of pure functions
over in-memory data. It reads no files and makes no network calls. Both
functions return aggregate dictionaries without an exported schema.

To count paired items from two saved run directories, use the offline reader
in [paired compare](paired_compare.md). It prints `describe_paired` counts only
and does not expose the research estimates or labels.

Use `describe_paired(reference, candidate)` for measured results. Its
`infergrade.experimental.paired_counts.v0` record contains the observations
below. It skips all interval calculations, tests and outcome labels.

`compare_paired` adds research estimates and proposed labels in
`infergrade.experimental.paired_analysis.v0`. **Keep those labels out of
recommendations.** In a boundary check with 300 independent items, each
with a 3% chance of a gain and no chance of a loss, the true difference
equals the 3-point margin. The current method called zero through four
observed gains equivalent for the tested item orders. Those counts have
a combined binomial probability of 5.24%. The finite bootstrap can depend
on item order. This example tests calibration. The frequency
of errors on real models remains unknown.

## Inputs

Each arm is one run (one session) built with `build_arm(observations,
protocol_fingerprint=..., scorer_version=..., panel_item_ids=None,
label=None, run_id=...)`. Each `run_id` must be a non-blank string naming the
run the observations came from. The analysis trims surrounding whitespace
before comparing and recording the two run IDs. It rejects control and
formatting characters inside those IDs. Protocol fingerprints and scorer
versions must contain non-whitespace text. A declared panel must list
individual non-blank item IDs. A bare string cannot declare a panel.
Two distinct runs may give identical answers. That pair stays analysable
because answer content is never used to decide whether two arms are one run.
Each observation is a mapping:

| Field | Meaning |
|---|---|
| `item_id` | Non-blank string, unique within the arm |
| `status` | `scored`, `invalid_output` (no parseable option), `unavailable_option` (an option that was not presented) or `missing` (no observation: runtime failure or not run) |
| `selected_option` | The chosen option, or null for `invalid_output` and `missing` |
| `correct` | Boolean for `scored`, null for `missing`, null or false for other statuses |
| `expected_option` | Optional answer key, checked against the grade, the supplied options and the other arm |
| `available_options` | Optional non-empty list of unique non-blank labels. A wrong answer outside the list becomes `unavailable_option` |

Unknown fields are refused, so a typo cannot drop evidence silently.

### Refusals

`PairedInputError` (a `ValueError` with a stable `reason`) is raised for:

- `missing_run_id`: an arm has no `run_id`, or a blank one.
- `same_run`: the same arm object is passed as both reference and
  candidate, or both arms carry the same `run_id`. A run paired with itself
  has zero discordance and would look like equivalence.
- `duplicate_item`: an item appears twice in one arm. Repeated attempts are
  separate arms and are never pooled as extra items.
- `item_mismatch`: the arms cover different items, or an observation falls
  outside a declared panel.
- `protocol_mismatch` / `scorer_mismatch`: protocol fingerprints or scoring
  versions differ. Both are required on every arm.
- `answer_key_mismatch`: `expected_option` or `available_options` differ on a
  shared item, including when only one arm carries it. Both arms carry the
  same key or neither does. Items missing in either arm are not checked.
- `grade_mismatch`: a grade contradicts the answer key, or the same selected
  option has different grades or availability in the two arms.
- `invalid_observation`, `invalid_arm`, `empty_panel`: malformed input.

The codes are listed in `REFUSAL_REASONS`; raising an unregistered code is a
programming error. Each code has a test that produces it from a concrete input.

### Missing observations

Declare the panel with `panel_item_ids` to turn an absent item into a
`missing` observation. Any missing observation in either arm makes the
comparison `withheld_incomplete`: no interval, no test, no label, no
imputation. Counts over the items observed in both arms are still reported
for diagnosis, marked `partial: true` in both `answer_churn` and
`correctness_changes` (with `items_compared`); they are not a panel result.
`delta_points` and absolute accuracy for an incomplete arm are null. Without a declared panel,
an item present in only one arm is an `item_mismatch` refusal.

## What is reported

Three measures, kept separate. Direction is always candidate minus reference.

1. **Absolute result per arm** on the full panel denominator: correct,
   incorrect, invalid outputs, unavailable options, missing and accuracy.
   Invalid outputs and unavailable options count as incorrect and are
   also reported separately. `unavailable_option_known` counts answers known to fall outside
   the options presented (reported by the caller or detected against
   `available_options`). `unavailable_option` is the panel count and is null
   (not assessed) unless every observed scored answer carries
   `available_options`; `unavailable_option_unassessed_items` says how many
   could not be checked. A zero that only reflects missing metadata is never
   reported.
2. **Answer churn**: same option, option changes (including transitions to or
   from an invalid output), wrong answer to a different wrong answer, and the
   option-change rate. An optional `focus_option` breaks option changes down
   by whether they involve that option. Churn never drives the outcome label.
3. **Correctness changes**: gains (reference wrong, candidate right), losses,
   net and discordant count, and `delta_points` = 100 × net / n.
   `both_correct` and `both_wrong` complete the four joint counts on
   observed pairs. `both_wrong` includes unchanged wrong answers and
   invalid outputs when neither answer was correct. Only changes between
   two different wrong options count toward `wrong_to_different_wrong`.

## Uncertainty

- **Exact McNemar**, two-sided, on the discordant items (gains versus losses):
  p = min(1, 2 × Σ_{k ≤ min(b, c)} C(b + c, k) / 2^(b + c)). With zero
  discordance p = 1.
- **Interval for `delta_points`**, at confidence 1 − alpha (default 95%), is
  the envelope of:
  - a seeded paired percentile bootstrap: items are resampled with
    replacement as pairs (default 10,000 resamples, seed 20261213), so both
    arms move together; and
  - a paired Wald interval with 0.5 added to each discordant cell, which keeps
    a non-zero width at zero discordance (half-width z / n).

  When fewer than 5 items are discordant, the interval is widened to at least
  ±3/n around the observed difference. The interval is clipped to ±100
  points. The bootstrap is deterministic for a given seed and Python's
  `random` implementation; the seed and resample count are recorded.

## Outcome labels

Evaluated in order. All thresholds are proposed policy values recorded under
`policy` in each result. Changing one is a reviewed code change, not an
argument.

| Outcome | Condition |
|---|---|
| `withheld_incomplete` | Any missing observation in either arm |
| `insufficient_data` | n < 100, or a margin m (points) is declared and n < 300 / m (that is, 3 / m with m as a fraction) |
| `equivalent_within_margin` | A margin is declared and the whole interval lies strictly inside (−m, +m). A note reports a detected difference only if the interval excludes 0 and the exact McNemar p-value falls below the adjusted detection threshold |
| `different_meaningful` | A margin is declared, a difference is detected, and the whole interval lies strictly beyond the margin on one side (an endpoint equal to the margin is not beyond it) |
| `different_size_unresolved` | A difference is detected (McNemar p below the detection threshold and the interval excludes 0), but neither row above holds, or no margin was declared |
| `unresolved` | Everything else. `unresolved_bound_points` gives the largest absolute interval endpoint |

Rules that prevent a false equivalence:

- There is no default margin. Equivalence and "meaningful" need a
  caller-supplied `margin_points` with a `margin_source` saying where it came
  from, declared before the comparison. Both are recorded.
- An interval that merely includes zero is `unresolved`, never "tied".
- Tiny samples are `insufficient_data` whatever the discordance.
- Zero or low discordance cannot produce a zero-width interval, because of the
  Wald adjustment and the ±3/n floor.

For several pairs, pass `comparisons` (per-pair Bonferroni: the detection
threshold becomes alpha / comparisons, which is never less conservative than
Holm), or apply `holm_adjusted_p` to the reported p-values. Scope, also
recorded in each result as `detection_adjustment`: the adjustment applies to
the two detection claims, `different_size_unresolved` and
`different_meaningful` (a meaningful difference also needs the adjusted
detection). It does not change the interval and does not apply to
`equivalent_within_margin`. `comparisons` is the caller's count of pairs it
reports together; the module cannot verify it. Equivalence uses the two-sided 1 − alpha interval (each
one-sided bound at alpha / 2, like two one-sided tests) and is not adjusted
for the number of comparisons; the margin check for a meaningful difference
also uses that unadjusted interval. This follows the proposed policy and is
pending simulation; multiplicity for equivalence and meaningful-difference
claims is an open decision.

Mapping to the policy table: the policy names refusals and missing items
"incomparable". Here a refusal raises `PairedInputError` (with a stable
`reason`) and missing items give `withheld_incomplete`; both correspond to
"incomparable" and neither produces a label.

`lineage` (`verified`, `claimed` or `unknown`, default `unknown`) records
whether the two files are known to come from one source. It does not change
the label. Unless it is `verified`, a note says to describe any difference as
between these two files, not as an effect of quantization.

## Feeding private records

Archives and raw answers stay out of this repository. To replay them, a
private script outside the repository reads the archived per-item records,
maps each to the observation shape above in memory, builds two arms with the
archive's protocol fingerprint and scorer version, and calls `describe_paired`.
The churn and correctness counts can then be checked against any aggregate
counts stored with the archive.

`describe_paired` omits arm labels and selected-option histograms.
Labels and histogram keys can contain private answer text. The optional
`focus_option` diagnostic accepts a single public choice code from A
through Z and repeats that code in the result. Observations can still use arbitrary option text.
Run IDs, protocol fingerprints and scorer versions also appear in the result.
Use opaque identifiers suitable for the intended audience. Small counts
can still identify individual responses, so review aggregates before sharing.

Keep `PairedArm.absolute()` and `compare_paired` output local. These research
tools retain the supplied arm labels and verbatim per-option histogram keys.
Use public codes for labels and focus options in any shared analysis.

## Limits

- One arm is one run. Multiple repeats or permuted option orders per item are
  not supported here; compare repeats as separate pairs.
- Pairing a run with itself is refused when both arms carry the same
  `run_id` or are the same object. A caller that assigns two different ids to
  one run defeats the check; the id must come from the run record.
- No probability-based measures, selection-bias diagnostics or rank
  correlations; those remain on the experimental branch.
- Thresholds (100 items, 3 / m, 5 discordant, ±3/n) are proposed and not yet
  validated against observed repeat floors. Treat the decision rules and their
  labels as internal until interval coverage and the tiny- and
  zero-discordance controls have been checked by simulation. Compare
  methods with the same predeclared margins.
- Results describe the two named result sets on one panel, protocol and
  scorer. They say nothing about other machines, runtimes or panels.
