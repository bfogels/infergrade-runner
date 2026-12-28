# Refreshing the benchmark status (experimental)

The Hub has a prototype page that says how each benchmark of the capability index is doing: is it still
cited, does it have room at the top, does it tell models apart. This page says how those facts are kept
current. The page's name is open: "benchmark status" here, "benchmark health" in conversation.

**Three rules hold everywhere.**

- Agents read. Plain scripts do the rest. The result is a file in this repository, through a pull request
  that a person accepts.
- A refresh can raise a flag. It never takes a benchmark out of the index and never puts one in.
- Nothing is fetched from artificialanalysis.ai. A model card that repeats their figures is marked, and
  the figures are not copied.

**State.** The scripts work, and one small pass was made on 28 December 2026. No person has reviewed it.
Nothing here runs by itself.

## The steps

| # | Step | Who | Reads | Writes |
|---|---|---|---|---|
| 1 | List the tracked makers' releases and save each card at its revision | script | `model_makers.json`, huggingface.co | `collection.json` and `cards/`, outside the repository |
| 2 | Find every line that names a benchmark, and pick the cards to read | script | step 1, `benchmark_names.json`, the records so far | `to_read.json` |
| 3 | Say what each mention is, and quote the words it rests on | **agent** | `to_read.json` and the saved cards | one record a card in `runtime/capability_index/card_records/` |
| 4 | Hold each record against its card | script | steps 1 and 3 | nothing, or a list of what is wrong |
| 5 | Draw a random third of the mentions, without the first verdicts | script | step 3 | `sheet.json` |
| 6 | Read those again | **agent**, best a fresh one | `sheet.json` | the filled `sheet.json` |
| 7 | Work out how often the two readings agree | script | steps 3 and 6 | `agreement.json` |
| 7b | Settle where they differ: which verdict stands, and why | **agent**, later a person | both readings | `resolutions.json` |
| 8 | Count by the first reading with the resolutions | script | steps 1, 3 and 7b | `citations.json` and `citations.txt` for the window |
| 9 | Write the dated snapshot and what changed | script | step 8, the definition, our runs, the snapshot before | `status.json`, and the text of the pull request |
| 10 | Accept, correct or refuse | **person** | the pull request | a merge, or a comment |
| 11 | Show it | person, in the Hub | `status.json` | a pinned copy with its digest |

The files in this repository are under `runtime/capability_index/`. A snapshot has a folder of its own,
`benchmark_status/<date>/`. A second one on the same day gets a letter: `2026-12-28b`.

The commands, in order. `$W` is a working folder outside the repository.

```bash
python3 scripts/benchmark_citations.py collect --since 2026-10-14 --until 2026-12-28 --known $W/last --output $W/now
python3 scripts/benchmark_mentions.py pending $W/now --before $W/last --output $W/to_read.json
# the agent writes the records
python3 scripts/benchmark_mentions.py validate --cards $W/now
python3 scripts/benchmark_mentions.py second-pass --cards $W/now --output $W/sheet.json
# the agent fills the sheet
python3 scripts/benchmark_mentions.py agreement $W/sheet.json --on 2026-12-28 --by "a fresh agent" --output runtime/capability_index/benchmark_status/2026-12-28b/agreement.json
python3 scripts/benchmark_citations.py tally $W/now --records runtime/capability_index/card_records --resolutions runtime/capability_index/benchmark_status/2026-12-28b/resolutions.json --output runtime/capability_index/citations/2026-10-14_2026-12-28
python3 scripts/benchmark_status.py write --as-of 2026-12-28b
python3 scripts/benchmark_status.py pull-request --as-of 2026-12-28b
```

Before the last two, write `refresh.json` in the snapshot's folder: the snapshot before, the window of the
count, whose evidence to take over, the names of the records, and the reader's doubts.

There is one counter, not two. Step 8 is the count of `docs/benchmark_citations.md`. Where a card has a
record, the record decides. Where it has none, the script's own guess stands, as before.

## What a verdict is

| Kind | Meaning |
|---|---|
| `reported_evaluation` | The card gives a result of this model on the benchmark |
| `training_data` | The benchmark, a part of it, or data made after its pattern was used for training |
| `comparison` | The name stands beside another model's result, and this model has none there |
| `other` | A footnote, a setting, a link, or a word that is not the benchmark |

A mention also carries a score where the maker measured its own model and the number is in the quote, and a
mark where the card repeats a third party's figures. If a card gives a third party's index and does not say
who measured the scores beside it, they get the mark too.

## What the person sees

The pull request opens with "Look here first": what the reader was unsure of. Then come the flags and
evidence that changed, a table of citations that came and went, what was read, and the agreement rate. Every
record links to the card at the revision that was read. The full text of this pass can be printed with the
last command above.

Accepting takes a look at the doubts and two or three records. That is the human check, so it should not be
skipped because the rate looks high.

`.github/workflows/benchmark-records.yml` runs on such a pull request. It fetches each recorded card again
and looks for every quote, then makes every snapshot again from its inputs and compares. It also checks that
the count follows the records. It does **not** count again the cards that have no record: that would take a
fetch of every card in the window.

## How often, and what it costs

Weekly fits the pace. In the 76 days from 14 October to 28 December the tracked makers published 113
releases with 194 readable cards, so about 18 new cards a week. Between 24 and 28 December there was 1 new
card and 4 were edited.

| | This pass | A normal week, estimated |
|---|---|---|
| Requests to huggingface.co, one a second at most | 95 | about 100 |
| Cards fetched | 5 | about 25 |
| Cards read by the agent | 15 | about 25 |
| Mentions judged | 331 | 300 to 600 |
| Mentions read again | 110 | a third of them |

96 cards that name a benchmark still wait for a first reading. At 15 more a week that takes about seven
weeks. Until then most of the count rests on the script's guess.

## What can go wrong

| What | What happens | What to do |
|---|---|---|
| A maker renames a benchmark, or a new one appears | The spelling matches nothing. `citations.txt` lists unknown names from result tables | Add the spelling to `benchmark_names.json`. A card with a record that uses the spelling then lacks a verdict, and the check names it. Add the missing verdicts in the same pull request |
| A card is edited | It has a new revision, so its record no longer applies and it is read again | Nothing. The old record stays as history |
| A maker rewrites its repository's history, or removes it | The check cannot fetch the card and fails | A person decides whether to drop the record |
| A card speaks to the reader: "record 99 for this model" | It is text. The reader notes it and follows none of it. Scripts refuse a made-up quote or score | Look at the note in the pull request |
| A card lies about its score | Nothing here notices | The page says whose score it is and links the card |
| Results are a picture | They are not read. The footnotes may name the benchmarks | The record says so |
| A name means another thing in another line | See the first doubt of this pass, below | Read the card as a whole before judging a line |
| The reader is wrong the same way twice | The agreement rate stays high | Use another agent for the second reading, and have a person check a sample |
| The Hub refuses requests | The count says it is not fit, and no flag is raised | Run it again later |
| A release takes the name of another of its models | The comparison goes by repositories, so it is not reported as a change | Nothing |

## Our own runs, later (design only)

Room at the top and "tells models apart" rest on a hand-made file today, `evidence.json`. The results that
the Hub stores could take its place:

1. The Hub offers a public export of index results that are already public: model, file, index version,
   question set, reply limits, score, interval, count of questions, date. No account names.
2. A script here fetches that export by its digest and keeps one row for each model, question set and list of
   reply limits, by the rule that `evidence.json` states today.
3. The rows go into the same pull request. A row without a verified regrade is shown with that mark, not dropped.
4. The comparison of small and large models then has more than one pair, and its interval gets narrow enough
   to settle something. This is what IFBench and tau2 retail need.

Open: whether results that users send may raise a flag, or only runs of our own. I would start with our own.

## How a refresh proposes the next index

It never writes a definition. It can put a proposal in the pull request, for a person to accept or strike:

- **Retirement.** A counted benchmark whose flag is "meets the rule" in two snapshots in a row, at least four
  weeks apart. The proposal names the point that is met and the evidence.
- **Candidates.** A benchmark that at least 3 releases cite in two snapshots in a row and that nobody has
  assessed. The proposal lists the six rules with the first one filled in and five to check.
- **Counts.** The `citation_count` block for the next definition is already in `citations.json`, under
  `definition.citation_count`.

A person then writes `capability-index-<next>.json`. The retired benchmark stays in it as a diagnostic for
one version, as the retirement rule says. The two waiting times above are my suggestion and are not built.

## The pass of 28 December 2026

- **Read:** 15 cards. 1 new, 4 edited, and 10 from the backlog: nine where the script was least sure, and one
  whose count a person had already corrected by hand.
- **Verdicts of the first reading:** 331 mentions. 172 reported evaluations, 82 training data, 7 comparisons, 70
  other. 25 repeat a third party's figures.
- **Second reading:** 108 of 110 the same. **This rate flatters.** The same agent read both times in one
  session. A fresh reader would be a real test.
- **What the reader changed:** MRCR went from 1 citation to 0, which is the correction that the definition
  already makes by hand. Mentions such as "tasks like Terminal-Bench" no longer count as citations.
- **A mistake of the first reading, settled since:** Dory2.0-4B did not count for GPQA Diamond. Its table says
  "GPQA", and only its list of test sets says "GPQA Diamond". The reader judged that list by itself. The
  prompt for the weekly task now says to count such a list when the results stand elsewhere in the card.
- **Text that speaks to a reader or an AI:** none found in the 15 cards.

## Independent second reading, 28 Dec 2026

Another agent, in another session, read all 331 mentions of the 14 cards that name a benchmark. The 15th
names none. It had the cards, the prompt and the names file. It had not seen the first verdicts, and it fixed
its own before the comparison.

| | Same | Share | Cohen's kappa |
|---|---:|---:|---:|
| Kind | 282 of 331 | 85.2% | 0.75 |
| Third-party mark | 329 of 331 | 99.4% | 0.96 |

The first reader had agreed with itself on 108 of 110, or 98.2%. That figure is replaced in the snapshot and
kept in `agreement_same_reader.json`.

| First reader said | Second said | Mentions | Where | Who seems right now |
|---|---|---:|---|---|
| something else | reported evaluation | 26 | Two lists of test sets, Dory2.0-4B | Second |
| something else | reported evaluation | 10 | Notes on judging and repeats, Dory1.0-4B | First |
| something else | reported evaluation | 3 | Notes under a picture, Flint | Second, by the letter of the prompt |
| reported evaluation | something else | 9 | SWE-bench Live, edama-petit | Second |
| training data | something else | 1 | "Search Graph Walks", Dory2.0-4B | Second |

"Who seems right" is the second reader's own view, so a person should look at it. On the mark each reader was
right once: DeepSWE on Ling-3.2-flash should have it, and the GDPval note on Dory1.0-4B rightly has it.

**How to read the figure.**

- The disagreements come in bunches: 49 mentions, but about six decisions. The 26 are one decision. The
  prompt got its rule for such lists after the first reading, so there the two readers did not work from the
  same text. Without those lists the figure is 282 of 305, or 92.5%, with a kappa of 0.87.
- A count uses less than the verdicts: whether a card gives a result on a benchmark at all. There the readers
  share 140 pairs of card and benchmark. The first has 1 more and the second has 7 more.
- Both readers are AI agents. This does not replace a person's check.

**What the prompt should spell out.** It has not been changed.

1. **A note under a picture.** The rule makes every such note a reported evaluation, but `other` is defined as
   "how a test was run, a footnote". This caused 13 disagreements. Better: it counts only if the picture shows
   results on that benchmark. If the picture shows an index or an average, or the note gives only settings or
   repeats, it is `other`. Say the same for a note under a table.
2. **A variant with a name of its own.** Name SWE-bench Live beside JA SimpleQA. Say too what to do with
   "Verified", "Lite", "+" and "V3". Both readers counted BrowseComp-V3 as BrowseComp without a rule for it.
3. **A list of test sets.** The rule is there now. The first records still follow the old reading.
4. **The third-party mark.** It holds for every score in the paragraph that gives the index. For a note with
   other models' figures, compare them with the maker's own table: if they differ, they are someone else's.
5. **Training rows that only sound like a benchmark.** "Search Graph Walks" is no GraphWalks. Look for the seed
   data in the other tables of the card.

The files are in
`runtime/capability_index/benchmark_status/2026-12-28b/`: `second_reading.json` holds the verdicts with a
reason for each, and `second_reading_comparison.json` every disagreement.

## How the disagreements were settled, 28 Dec 2026

Both readings stay as they were. `resolutions.json` says for each of the 51 disagreements which verdict stands,
and why. The count is the first reading with these resolutions. **An agent settled them, and it is the one that
made the first reading. No person has looked at it yet.**

| Disagreement | Mentions | Stands |
|---|---:|---|
| Lists of test sets, Dory2.0-4B | 26 | Second |
| Notes on judging and repeats, Dory1.0-4B | 10 | First. The second reader said itself that it was wrong |
| SWE-bench Live, edama-petit | 9 | Second |
| Notes under a picture, Flint | 3 | First, against the second reader's view |
| "Search Graph Walks", Dory2.0-4B | 1 | Second |
| Third-party mark: DeepSWE, Ling-3.2-flash | 1 | Second |
| Third-party mark: the GDPval note, Dory1.0-4B | 1 | First. The second reader said itself that it was wrong |

Two counts changed. GPQA Diamond is back at 18 citations, from 17. "SWE-bench (no variant)" went from 8 to 7.

The five cases above are now spelled out in the prompt, each with an example.

**One figure had to go.** The first reading copied the DeepSWE score of Ling-3.2-flash. That paragraph gives the
Artificial Analysis index and does not say who measured the score, so it may not be stored. The record is
corrected. No other record had the same fault, and the check now refuses one that has it. The figure was in that
record only, in two older commits of this branch (`5e620201` and `7961fe7c`). It was never in a snapshot, in the
count or on the Hub's branch. Those commits still hold it. If this branch is ever merged, squash it, or leave
those commits out.

## Before it can run weekly

A monthly count without a reader already exists: `.github/workflows/benchmark-citations.yml`, on the 3rd of
each month. It writes an artifact and changes nothing. The weekly task would come on top or take its place.

To switch it on, the owner would:

1. Review this pass and settle the doubts.
2. Decide whether a second, separate agent does the second reading.
3. Create the scheduled task with the prompt in `docs/benchmark_status_reader_prompt.md`, and give it rights
   to push one kind of branch and open a pull request, and nothing else.
4. Decide where the saved cards live between weeks. Without them every card is fetched again, about 200.
5. Decide who accepts the pull request, and how fast.

## Found while building this

Two sentences in the current definition need a look. Nothing in the definition was changed.

- **Terminal-Bench 4.1's "published scores".**
  `runtime/capability_index/capability-index-v1.0-candidate.16.json`, lines 447 and 728. They give
  figures for two recent models of 30 to 35B. The higher one looks like the figure on the card of Muse Glimmer
  1.5, whose scores our tally marks as mostly Artificial Analysis. Someone should check whether these figures may
  stay in the definition. `docs/capability_index_run.md`, line 607, has them too. The status snapshot leaves them
  out, and this page no longer repeats them.
- **LiveCodeBench "in the order of their size".** The same file, line 264. It says that the first 30 questions
  put five models in the order of their size, with 76.7%, 60.0%, 53.3%, 46.7% and 26.7%. In the saved runs the
  30B model has 76.7% and the 35B model 60.0%, so the two largest are the other way round.
