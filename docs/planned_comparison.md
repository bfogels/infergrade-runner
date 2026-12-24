# Planned comparison of several setups (experimental)

Use this when you compare one setup, such as Q8, with several others and want one promise for the whole list: the chance that
**any** answer in it is wrong is at most 5%. The promise needs a plan that is made before the runs.

Nothing in Runner or Hub uses it yet. Existing verdicts are unchanged. It is waiting for independent review.

## Use it

Write the [run request](public_harness_lane.md) of every setup first. Then, before any run:

```bash
python3 scripts/planned_comparison.py plan --panel mmlu-pro-compare-350-v1 --metric correct --comparator q8=q8.json --candidate q4=q4.json --candidate q3=q3.json --margin 0.05 --expected-spread 0.1 --output plan.json
```

**Record the digest that it prints somewhere else**, where others can see when you did it. After the runs, each of them regraded:

```bash
python3 scripts/planned_comparison.py decide --plan plan.json --recorded-sha256 DIGEST --comparator runs/q8 --candidate q4=runs/q4 --candidate q3=runs/q3 --output answer.json
```

Each setup gets `no_damage_beyond_margin` (or `equivalent_within_margin`, if you planned that with `--claim`), `damage_beyond_margin`,
`gain_beyond_margin` or `unresolved`. Gains and losses are treated alike. Write `q3=` if a planned setup has no finished run. It still counts. Leaving it
out is refused, because dropping a setup after seeing results breaks the promise.

**The plan ties each name to one setup**: model file, server build and settings, limits, harness, Runner code and panel, all from the
request. A run of any other setup under that name is refused, so results cannot change places. So are runs that began before the plan, other seeds than the
planned ones, one setup under two names, and everything that the comparison of two runs refuses. Servers have to be llama.cpp servers that Runner starts; plans for its vLLM container are not built yet. If you update Runner after planning, make a new plan before the runs.

**What the plan cannot show:** that it came first. The time in it is its author's word. Without `--recorded-sha256` the answer says so. It also cannot
show how often a setup was run before the runs you hand in.

## What the answer is about

This depends on how the questions were chosen, and the panel's pinned rule decides that. You cannot claim more than the rule supports.

| Questions | The answer is about | It assumes | Panels |
|---|---|---|---|
| Random sample | What these runs would have shown on the whole pool | That the draw had nothing to do with the answers | MMLU-Pro comparison panels, IFBench |
| Stratified sample | The same for its pools, each weighted by its number of questions here | The same | MMLU-Pro 28, BBEH mini, SuperGPQA |
| Fixed set | Exactly these questions, and no others | That questions, or groups, are independent of each other | LongBench v2, SciCode, BFCL, MRCR, and any panel with `--these-questions-only` |

"Random" means picked by a hash of the question's ID, which has nothing to do with its content.

**A fixed set answers a narrower question than it seems.** What varies there is only each answer from run to run. If a setup always gives
the same answers, its difference on the set is simply what you see. The set says nothing about other questions, however many it holds.

## Two tests

| | `pool_margin` | `unit_margin` |
|---|---|---|
| Used for | Right or wrong answers to single questions, drawn at random from a pool | Everything else: fixed sets, stratified samples, several seeds, partial grades, several questions on one document |
| Cost | About the same as today's interval | About 1.9 to 2.2 times as many questions |

**`pool_margin` counts exactly.** Each question of the pool is a gain, a loss or neither, and only the draw is random. So nothing about the questions has to be independent,
and a panel that takes most of its pool is no problem. The p-value is the worst case over all pools that fit what was seen.

**`unit_margin` multiplies one factor for each unit.** Half of the weight is on the size of bet that `--expected-spread` suggests, the other half on
four fixed sizes. All of them are fixed in the plan. The proof is short and stands in the module, for independent units and for draws without
replacement. It is on the safe side: in a search over many fixed panels and groups the worst error found was 1.0%, where 2.5% is allowed. A
search cannot prove that, the proof does.

**`--expected-spread` is the share of answers that you expect to change.** Only `unit_margin` uses it. A wrong guess costs questions and never makes an answer less safe.
Guess high: twice too large costs at most 3% more questions in the example below, half as large as it is costs about a quarter more.

## How many questions

These tables are **examples, not promises**. In all of them as many answers gain as lose. The columns for five setups assume the strictest step of the
correction, so the real chance for a list is higher.

**A random sample from a pool** (`pool_margin`). Only the numbers of gains and losses in the whole pool matter, not which questions they are. This is the exact chance of "no
damage" for a pool of 12,004 questions, like MMLU-Pro's:

| Questions drawn | Answers in the pool that change | 3 points, one setup / five | 5 points | 10 points |
|---:|---:|---:|---:|---:|
| 350 | 5% | 66% / 39% | 97% / 89% | 100% / 100% |
| 350 | 10% | 41% / 19% | 82% / 61% | 100% / 100% |
| 1,000 | 5% | 99% / 95% | 100% / 100% | 100% / 100% |
| 1,000 | 10% | 87% / 69% | 100% / 99% | 100% / 100% |

**A fixed set, or groups** (`unit_margin`). Here it matters which questions change. The example assumes single right-or-wrong questions that each change with the same chance,
independently. For an 80% chance of "no damage" they need:

| Margin | Answers that change | One setup | Five setups | Ten setups |
|---|---|---:|---:|---:|
| 3 points | 5% | 871 | 1,098 | 1,213 |
| 3 points | 10% | 1,646 | 2,076 | 2,283 |
| 5 points | 5% | 347 | 440 | 486 |
| 5 points | 10% | 613 | 774 | 852 |
| 5 points | 20% | 1,169 | 1,473 | 1,620 |
| 10 points | 10% | 172 | 215 | 236 |
| 10 points | 20% | 303 | 380 | 419 |

The spread is guessed right for one setup and 1.5 times too large for the lists. The chance does not rise evenly with the size.

**Real questions differ, and then the chance can be far lower.** With 700 questions, 3 points and 10% changed the example gives 33%. If always the same 35 questions gain and
the same 35 lose, there is no loss either, and the answer is never "no damage". Groups and partial grades are not covered by any figure here.

What sets of these sizes can say about their own questions in the same example, if 5% of the answers change:

| Questions | 3 points, one setup / five | 5 points | 10 points |
|---:|---:|---:|---:|
| 59 | 0% / 0% | 0% / 0% | 38% / 5% |
| 88 | 0% / 0% | 6% / 0% | 67% / 38% |
| 350 | 20% / 6% | 82% / 60% | 100% / 100% |
| 1,000 | 88% / 73% | 100% / 100% | 100% / 100% |

**So do not expect the 88 LongBench v2 documents to clear a setup at 3 or 5 points.** At 10 points it is possible, and they can show large damage.

## The correction

Alpha is split in two halves: 2.5% for wrong "no damage" answers in the whole list, and 2.5% for wrong "damage" and wrong "gain" together. Within each half, Holm's
method compares the smallest p-value with 2.5% divided by the number of statements, the next one with 2.5% divided by one fewer, and so on. It
stops at the first that fails. Three setups make three statements in the first half and six in the second. This holds for any relation between the setups' results, so a shared comparator is no problem.

`if_it_were_the_only_setup` shows the answer without the correction, and `compared_alone_today` shows today's comparison. Neither is
covered by the promise for the list.

## What it does not cover

- **An effect that a whole run shares**, such as a loaded machine. More questions do not help. Repeat whole runs.
- **How much the same setups differ from run to run**, for the samples. Their answer is about these runs.
- **Questions of a fixed set that depend on each other across groups.** LongBench v2 and SciCode have items with shared passages
  that are not one group here.
- **Several plans.** The promise holds within one plan. If you make a second plan after seeing the first result, use new questions.
- **Cut-off replies.** `with_cut_off_replies` shows each answer if they all counted as lost and as won. If it changes, the answer holds only at this token limit.
- Several metrics, panels or margins at once. A plan has one of each.
- It does not say that a setup is good. The comparator is a reference and not the truth.
