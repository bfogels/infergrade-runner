# Which benchmarks do new model cards cite? (experimental)

The capability index takes a benchmark in when current model cards cite it, and retires one when
they stop. `scripts/benchmark_citations.py` counts that, so the count can be made again every
month instead of once by hand. It reads the public model cards of new open-weight text models on
Hugging Face and says, for each benchmark, in how many releases a card reports it.

**State:** experimental. It decides nothing. It changes no definition and no code: a person reads
the report and writes the next definition. It asks no model and runs no benchmark.

## Run it

```bash
python3 scripts/benchmark_citations.py collect --since 2026-10-14 --until 2026-12-24 --output /tmp/citations
python3 scripts/benchmark_citations.py tally /tmp/citations
```

Plain Python 3.9 or newer, nothing to install, no token and no login.

`collect` asks huggingface.co only, one request at a time with a second between requests, and
waits when the Hub says to slow down. A window of ten weeks takes about 280 requests and five
minutes. `--days 60` in place of `--since` means the 60 days up to `--until`, or up to today. It writes:

| File | What it holds |
|---|---|
| `collection.json` | Every release: its repositories with id, creation time, revision, licence, gated or not, the Hub's parameter count, and the size the release was placed by. What was left out, and why. No card text |
| `cards/*.md` | The README of each model that was read, at the revision in `collection.json`. These stay on your machine |

`tally` reads that folder and needs no network. `--definition NAME` compares with another index
definition than the current one, `--definition none` with none. It writes, into the same folder
or `--output`:

| File | What it holds |
|---|---|
| `citations.txt` | The report, also printed |
| `citations.json` | The same and more: every release with its models, revisions and the benchmarks each card names; every count with the releases behind it; every unrecognised name. Of the cards' text, nothing but those names, which are table labels of at most 60 characters |

## What counts

**A release** is one model, or several variants of one model published together, by a maker in
the makers file. The rule is applied by the script and printed at the end of every report:

- Its repositories were created in the window (Hugging Face `createdAt`, UTC) and are public.
  Each has the pipeline tag `text-generation` or `image-text-to-text`, or no pipeline tag and a
  chat template.
- **Left out:** a quantisation, adapter, merge or draft model of another organisation's model; an
  adapter, merge or draft model of the maker's own; and helper models for speculative decoding,
  known by a tag or by a word in the name.
- **Kept:** a fine-tune, of the maker's own base model or of someone else's. Makers publish
  post-trained models under their own names with their own evaluations, and those cards say
  which benchmarks are in use. `count_fine_tunes_of_other_makers` in the makers file turns
  fine-tunes of other organisations' models off.
- **Formats are one model.** `Dory-4B-BF16`, `Dory-4B-NVFP4` and `Dory-4B-GGUF` are the model
  `Dory-4B`. So is a repository that declares itself a quantisation of the maker's own
  repository. A new format of a model from before the window is left out. So is a format of a
  model that the rule leaves out, or that has another pipeline tag: a GGUF copy of a skipped
  model is skipped with it.
- **Variants are one release.** Models of one maker with the same base name count once when they
  were first published within 30 days of the first of them. The base name is the name up to the
  first size, without variant words such as mini, flash, base or preview: `Sage-9B-Base`,
  `Sage-9B-Instruct`, `Sage-27B` and `Sage-Flash-4B` all have the base name `sage`. The days are
  counted from the first model, not from the one before, so a release never spans more than 30.
- **Organisations of one company are one maker.** Entries of the makers file with the same `who`
  (`facebook`, `meta-llama` and `meta-models` are all Meta) share their models: one model under
  two of them is one model with two repositories, and counts once.
- **One card is read for each model:** the repository named like the model, else its other
  repositories, full copies before quantised ones. A gated repository is never read. A model
  whose repositories are all gated is listed as "gated, not read".

**A benchmark is cited as an evaluation** by a release when the card of any of its models names
it outside a training-data section. Nearly all such names stand in a results table or an
evaluation section; `citations.json` says for each card where the name stood (`table`,
`evaluation section`, `elsewhere`), and how many releases name a benchmark only elsewhere.

**A benchmark is named as training data** when it stands under a heading that names data:
"Training data", "Datasets", "Pre-training corpus". These are counted apart and never as
citations. "Evaluation dataset" and "Results of training on our data" are evaluation. A heading
that says only "Training" or "Fine-tuning" changes nothing.

**Problems.** `collection.json` and `citations.json` carry a list `problems`. A count with a
problem in it is wrong, and says so in its first lines. These are problems:

- a listed maker for which the Hub lists no model at all (renamed, removed or misspelled: the Hub
  answers an unknown organisation with an empty list);
- a repository the Hub lists without a creation date;
- a README of a repository that is not gated which the Hub refuses, cuts short or sends larger than 2 MB
  (a repository without a README is no problem);
- a refused answer to the question whether a repository exists, which decides whether a new format
  belongs to an older model;
- a maker's list that could not be fetched.

**Sizes.** Small is up to 8B parameters, medium over 8B to 20B, large over 20B, by total
parameters. A mixture-of-experts model is placed by its total, and its active parameters are
noted beside it. The size is what the name states (`35B-A3B`), else the Hub's parameter count,
else the first "N billion parameters" in the card. In a size class a benchmark counts when the
card of a model of that class names it, so a release with an 8B and a 30B model can count in
small and in large, and once overall.

## Read the report

| Part | How to read it |
|---|---|
| Releases with a card read | How many releases there were. "That cite a known benchmark" is the number to take shares of: makers also publish checkpoints and narrow models whose cards report nothing |
| Cited as an evaluation | Releases per benchmark, overall and in each size class. Versions are separate lines: Terminal-Bench 2.1 is not Terminal-Bench 4.0 |
| Versions taken together | The same for a whole family, and for versions close enough to be one line, such as Terminal-Bench 4.x |
| Named in a training-data section | A reason to open those cards, not proof. A card may list a benchmark's separate training split, or tasks "like" a benchmark |
| "NOT A COUNT TO ACT ON" | Printed first when the count is not fit for the definition's rules (below). The numbers are still shown, and nothing is flagged or starred |
| Against the definition | Each component of the index with the releases that cite its benchmark, and what the definition's rules say (below) |
| Most cited benchmarks the definition does not hold | Candidates. A star means the citation test of the admission rules is met |
| Names in no list of spellings | Row and column labels of result tables that stand beside known benchmarks and match no spelling. New benchmarks show up here first, among labels that are not benchmarks. A label is kept when two releases have it, or when one has it and it looks like a benchmark's name, and only when it is at most 60 characters long |
| A picture that looks like results | Cards whose text names no known benchmark and that show such a picture. Their tables may be images, which are not read |
| Not read | Gated models, and models without a README |
| Organisations outside the makers file | Who else published much-downloaded models of their own in the window |

## How it feeds the definition's rules

The index definition (`runtime/capability_index/<index>.json`) states when a benchmark is taken in
and when it is retired. A count can apply part of that, and the report says which part:

| Rule in the definition | What the count applies | What stays with a person |
|---|---|---|
| Admission: "cited in current model release cards, or on an actively updated public list" | Cited by at least 3 releases in the window, overall or within one size class (`ADMIT_AT` in the script) | Public lists |
| Admission: room at both ends, runs on one machine, graded by code, affordable, nothing of our own | Nothing | All of it |
| Retirement: "no longer cited" | No release in the window cites the component's benchmark | Whether one quiet window is enough |
| Retirement: "its questions are known to be in training data" | A release names the benchmark in a training-data section | Reading the card: was it the test questions? |
| Retirement: "no longer tells models apart" | Nothing | All of it |

**The rules are applied only to a count that is fit for them:** nothing went wrong while
collecting, a card was read for at least half of the releases, and at least 10 releases cite a
known benchmark (`FIT_CITING` in the script). When the Hub refuses the cards, no card names
anything, and without this every counted component would read as no longer cited. An unfit count
keeps its numbers, says why it is unfit in its first lines and in `fit_for_the_rules`, and raises
no flag and no star.

Retirement flags are raised for counted components only. A diagnostic is shown with its count.
When cards cite another version of a component's benchmark more often than the version the
index runs (tau3-bench against tau2-bench), the report says so under the component.

A component is matched to a benchmark by its id, which the names file lists under `components`,
or else by its name. A component that matches nothing is reported as not counted, never as not cited.

A definition records the count it was written against, in its `citation_count` block.
`citations.json` holds that block ready for the next definition file, under
`definition.citation_count`: the window, the day of the count, the number of releases, and for
every component the releases that cite its benchmark, overall and by size class, with the
version of the benchmark that was counted. A person pastes it. The script never edits a
definition, because a definition is replaced by a new file and never changed.

## Snapshots

`runtime/capability_index/citations/<since>_<until>/` holds `citations.json` and
`citations.txt` of a count that a definition was held against: ids, dates, revisions and counts.
Of the cards' text it holds nothing but the unrecognised table labels, each at most 60 characters. A card can be read again at its revision:
`https://huggingface.co/<repository>/blob/<revision>/README.md`.

## Keep the lists current

**The makers file**, `runtime/capability_index/model_makers.json`:

- `makers`: the organisations whose models count, by their name on the Hub. Add one line. `who`
  names the company: give two organisations the same `who` when one company publishes under both.
- `not_makers`: organisations the report should stop suggesting, with the reason.
- `skip`: single repositories to leave out, each with an `id` and a `why`.
- `format_words`, `variant_words`, `helper_tags`, `helper_words`: the words the release rule goes
  by. Add a word when a new format (`mxfp8`) or a new kind of helper shows up as a release of its own.
- `pipeline_tags`, `together_days`, `count_fine_tunes_of_other_makers`, `discovery`: the rule's settings.

Every report ends with the organisations outside the file that published much-downloaded models
of their own in the window. Move each to `makers` or to `not_makers`.

**The names file**, `runtime/capability_index/benchmark_names.json`, one benchmark a line:

```json
{"id": "tau3_bench", "name": "tau3-bench", "aliases": ["tau3", "tau-3"], "family": "tau-bench"}
```

- `name` and `aliases` are the spellings. Upper and lower case are the same. A hyphen, space or
  underscore between the parts of a name may be left out or swapped, and a `v` may stand before
  a number, so `Terminal-Bench 2.1` also finds `TerminalBench-v2.1`. `tau`, `2` and `3` also find
  τ, ² and ³. Where two spellings fit at one place, the longer wins: `HLE-Diamond` is never also `HLE`.
- `exact_case` makes case count. A name needs it when it is an ordinary word (RULER) or runs
  together into one (MultiPL-E would find "multiple").
- `family` ties versions and variants together. `group` ties versions that are shown as one line.
- `components` names the index components that run this benchmark.
- `versions_follow` on the entry without a version reports a number that no other entry covers
  ("Terminal-Bench 5.0") as an unrecognised name.
- `not_benchmarks` are table labels that are never benchmarks, such as "Average".

When the report shows an unrecognised name that is a benchmark, add it. When it is a new spelling
of a known one, add it to `aliases`. The tests refuse a spelling that belongs to two benchmarks.

## The monthly run

`.github/workflows/benchmark-citations.yml` runs `collect` and `tally` for the last 60 days
against the current definition, puts the report in the job summary and keeps `citations.json`
and `citations.txt` as an artifact for 90 days. It uses no token, commits nothing and opens
nothing. The job turns red, after the report is kept, when the count has a problem or is not
fit for the definition's rules.

It runs by hand ("Run workflow") and on the 3rd of every month. **A schedule fires only from the
repository's default branch.** On any other branch, such as `develop-claude`, only the run by
hand works, with that branch chosen.

## What it cannot see

The report repeats this list.

- **Tables published as images.** Many cards show their results only as a picture. Those
  benchmarks are not counted. The report names the cards that show such a picture and no known
  benchmark in their text.
- **Gated repositories.** They are listed and never read.
- **Anything but the README:** papers, blog posts, and the card's metadata block.
- **Passing remarks.** A name outside a table or evaluation section counts too. That is rare, and counted apart.
- **Training data named in running text**, or under a heading that says only "Training".
- **Makers outside the makers file.** The search for unlisted makers looks only at the Hub's most
  downloaded and trending text models.
- **Release-rule edges.** The rule goes by names, dates, tags and declared base models.
  Checkpoints, helper models and narrow fine-tunes count as releases when nothing declares what
  they are. Versions published together (4 and 4.1) are two releases. Models with one base name
  published more than 30 days apart are two releases, and two different models with one base
  name published within 30 days are one. A repository with another pipeline tag, such as
  `any-to-any`, is not counted.
- **A repository created before the window and made public inside it.** The Hub gives the day a
  repository was created, not the day it was published. Such a model is taken for an older one
  and left out with its formats.
- **Sizes.** The Hub's parameter count can differ from the size in a name. The name wins.
- **Meaning.** The count says a card names a benchmark. It does not say with which harness,
  settings or version of the questions, or whether the number is the maker's own.
