# Planned comparison of several setups (experimental)

Use this when you compare one setup, such as Q8, with several others and want one promise for the whole list: the chance that
**any** answer in it is wrong is at most 5%. The promise needs a plan that is made before the runs.

Nothing in Runner or Hub uses it yet. Existing verdicts are unchanged. It is waiting for independent review.

## Use it

Before any run:

```bash
python3 scripts/planned_comparison.py plan --panel mmlu-pro-compare-350-v1 --metric correct --comparator q8 --candidate q4 --candidate q3 --margin 0.05 --expected-spread 0.1 --output plan.json
```

After the runs, each of them regraded:

```bash
python3 scripts/planned_comparison.py decide --plan plan.json --comparator runs/q8 --candidate q4=runs/q4 --candidate q3=runs/q3 --output answer.json
```

Each setup gets `no_damage_beyond_margin` (or `equivalent_within_margin`, if you planned that with `--claim`), `damage_beyond_margin` or
`unresolved`. Write `q3=` if a planned setup has no finished run. It still counts. Leaving it out is refused, because dropping
a setup after seeing results breaks the promise.

The command also refuses runs that began before the plan, other panels, other numbers of runs, and everything that the
[comparison of two runs](public_harness_lane.md) refuses. The time in the plan is its author's word. To prove it to others, publish
the plan's digest before the first run.

## What the answer is about

This depends on how the questions were chosen, and the panel's pinned rule decides that. You cannot claim more than the rule supports.

| Questions | The answer is about | Panels |
|---|---|---|
| Random sample | The pool they were drawn from | MMLU-Pro comparison panels, IFBench |
| Stratified sample | The pools, each weighted by its number of questions here | MMLU-Pro 28, BBEH mini, SuperGPQA |
| Fixed set | Exactly these questions, and no others | LongBench v2, SciCode, BFCL, MRCR, and any panel with `--these-questions-only` |

"Random" means picked by a hash of the question's ID, which has nothing to do with its content.

**A fixed set answers a narrower question than it seems.** What varies there is only each answer from run to run. If a setup always gives
the same answers, its difference on the set is simply what you see. The set says nothing about other questions, however many it holds.

## Two tests

| | `exact_margin` | `unit_margin` |
|---|---|---|
| Used for | Right or wrong answers to single questions, drawn at random from a pool of at least ten times as many | Everything else |
| Needs | All questions drawn from one pool | Only that questions, or groups, are independent of each other |
| Several questions on one document, several seeds, partial grades | No | Yes, with the group as the unit |
| Cost | About the same as today's interval | About 1.9 to 2.2 times as many questions |

The pool must be ten times as large because a sample that takes most of its pool behaves like a fixed set. In a search with panels of
64, 134 and 350 questions and pools in which some questions always change and the rest never, `exact_margin` was wrong in up to 3.5% of
cases when the panel was the whole pool, and in at most 2.5% from twice the panel on.

`unit_margin` multiplies one factor for each unit. Half of the weight is on the size of bet that `--expected-spread` suggests, the other half on
four fixed sizes. All of them are fixed in the plan. The proof is short and stands in the module. It is on the safe side: in a search over many fixed panels and groups the worst error found was
1.0%, where 2.5% is allowed. A search cannot prove that, the proof does.

**`--expected-spread` is the share of answers that you expect to change.** A wrong guess costs questions and never makes an answer less safe.
Guess high: twice too large costs at most 3% more questions in the table below, half as large as it is costs about a quarter more.

## How many questions

For an 80% chance of "no damage" when nothing really changed:

| Margin | Answers that change | Random sample, one setup | Fixed set or groups, one setup | The same, five setups | Ten setups |
|---|---|---:|---:|---:|---:|
| 3 points | 5% | 437 | 871 | 1,098 | 1,213 |
| 3 points | 10% | 873 | 1,646 | 2,076 | 2,283 |
| 5 points | 5% | 157 | 347 | 440 | 486 |
| 5 points | 10% | 314 | 613 | 774 | 852 |
| 5 points | 20% | 628 | 1,169 | 1,473 | 1,620 |
| 10 points | 10% | 79 | 172 | 215 | 236 |
| 10 points | 20% | 157 | 303 | 380 | 419 |

The first column of numbers is today's planning formula, which falls short of 80% when few answers change
(see [paired difference](paired_difference.md)). The others are exact for single questions, with the spread guessed right for one setup and 1.5 times too large for the lists.
For lists they assume the strictest step of the correction, so the real chance is higher. The chance does not rise evenly with the size.

What the panels we have can say about their own questions, if 5% of the answers change and nothing really changed:

| Questions | 3 points, one setup / five | 5 points | 10 points |
|---:|---:|---:|---:|
| 59 | 0% / 0% | 0% / 0% | 38% / 5% |
| 88 | 0% / 0% | 6% / 0% | 67% / 38% |
| 350 | 20% / 6% | 82% / 60% | 100% / 100% |
| 1,000 | 88% / 73% | 100% / 100% | 100% / 100% |

**So the 88 LongBench v2 documents have almost no chance to clear a setup at 3 or 5 points.** At 10 points the chance is fair, and they can show large damage.

## The correction

Each statement has its own half of alpha: 2.5% for wrong "no damage" answers in the whole list, 2.5% for wrong "damage". Within each half, Holm's
method compares the smallest p-value with 2.5% divided by the number of planned setups, the next one with 2.5% divided by one fewer, and so on. It
stops at the first that fails. This holds for any relation between the setups' results, so a shared comparator is no problem.

`if_it_were_the_only_setup` shows the answer without the correction, and `compared_alone_today` shows today's comparison. Neither is
covered by the promise for the list.

## What it does not cover

- **An effect that a whole run shares**, such as another build, a loaded machine or a changed template. More questions do not help. Repeat whole runs.
- **Questions that depend on each other across groups.** LongBench v2 and SciCode have items with shared passages
  that are not one group here.
- **Several plans.** The promise holds within one plan. If you make a second plan after seeing the first result, use new questions.
- **Cut-off replies.** `with_cut_off_replies` shows each answer if they all counted as lost and as won. If it changes, the answer holds only at this token limit.
- Several metrics, panels or margins at once. A plan has one of each.
- It does not say that a setup is good. The comparator is a reference and not the truth.
