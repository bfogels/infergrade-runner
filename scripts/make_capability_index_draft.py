#!/usr/bin/env python3
"""Make a draft of index v0.1 from the definition of candidate.16. There are two, which ask and count the same.

  python3 scripts/make_capability_index_draft.py                 # writes runtime/capability_index/capability-index-v0.1.json
  python3 scripts/make_capability_index_draft.py --stable-ids    # writes capability-index-v0.1-stable-ids.json
  python3 scripts/make_capability_index_draft.py --check         # exit 1 if the file is not what this script writes

The first stores its tiers as `standard` and `complete`. The second keeps candidate.16's stored ids, `quick` and `standard`, and
gives each the name that a person reads, and types after --tier-name: Standard and Complete. One of them is to be chosen, and the other deleted.

To change the draft, change this script and run it: a test holds the file against it. It also reads the harness locks and
scoring versions of this checkout, so run it again when one of those changes. Once v0.1 is published its file stays as it
is. The next version then gets a new file and this script is no longer run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python/runner-core/src"))
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_scoring as scoring  # noqa: E402

DEFINITIONS = ROOT / "runtime/capability_index"


def words(v):
    if isinstance(v, dict):
        return {k: words(x) for k, x in v.items()}
    if isinstance(v, list):
        return [words(x) for x in v]
    if not isinstance(v, str):
        return v
    v = re.sub('\\bthe standard tier\\b', 'the Complete tier', v)
    v = re.sub('\\bThe standard tier\\b', 'The Complete tier', v)
    v = re.sub('\\bthe quick tier\\b', 'the Standard tier', v)
    v = re.sub('\\bThe quick tier\\b', 'The Standard tier', v)
    return v


def cut(text, start, end, words):
    """Replace the one passage from `start` up to `end`. What it said is not repeated here."""
    a = text.index(start)
    b = text.index(end, a)
    assert text.count(start) == 1
    return text[:a] + words + text[b:]


def with_stable_ids(d):
    """The same draft with candidate.16's ids for its tiers and the new names beside them. No panel, limit or weight is touched."""
    ids = {'standard': 'quick', 'complete': 'standard'}
    d['index'] = 'capability-index-v0.1-stable-ids'
    d['changes'] = {'v0.1-stable-ids': d['changes']['v0.1'].replace(
        "(1) The tiers have new names. Standard is candidate.16's quick tier and Complete its standard tier.",
        "(1) The tiers have names to read and type, and keep the ids that are stored and sent. The tier quick is called Standard, and the tier standard is called Complete.")}
    assert 'keep the ids' in d['changes']['v0.1-stable-ids']
    d['tiers'] = {ids[tier]: {'name': tier.capitalize(), **one} for tier, one in d['tiers'].items()}
    b = d['batches']
    b['first_tier'], b['larger_tier'] = ids[b['first_tier']], ids[b['larger_tier']]
    b['tiers'] = b['tiers'].replace('(`complete` below)', '(`standard` below, the id that Complete is stored under)')
    b['tiers'] = b['tiers'].replace('`run --tier standard --batch N`', '`run --tier-name standard --batch N`')
    assert 'stored under' in b['tiers'] and '--tier-name' in b['tiers']
    for one in b['components'].values():
        one['standard'] = one.pop('complete')
    r = d['reply_limits']
    r['by_tier'] = {ids[tier]: one for tier, one in r['by_tier'].items()}
    r['minutes']['quick'] = r['minutes'].pop('standard')
    return d


def build(d, harness, stable_ids=False):
    """The draft, from the definition `d` and the harness locks. Every replaced sentence has to be there, or this stops."""
    d['index'] = 'capability-index-v0.1'
    d['state'] = 'draft'
    d['succeeds'] = 'capability-index-v1.0-candidate.16'
    d['changes'] = {
        'v0.1': ('A draft of the first public version, which counts what capability-index-v1.0-candidate.16 counts, on the same '
         'questions with the same reply limits, sampler rule, floors and weights. So a Standard run here is the same measurement'
         ' as a quick run there, and a Complete run counts the same as a standard run there. What is new: (1) The tiers have new'
         " names. Standard is candidate.16's quick tier and Complete its standard tier. (2) Complete no longer asks OpenAI MRCR,"
         ' which candidate.16 asked and never counted. The index is the same number without it. (3) There is no full tier. Its '
         'further questions are the later batches (run --batch), and what it only showed is among the extras. (4) `extras` lists'
         ' what a person can add to either tier, with what each answers, how long it was seen to take and what it needs. An '
         'extra never moves the index. (5) Each benchmark carries `asked_with`: the harness lock, the scoring version and what '
         "is sent of the model's own earlier reasoning. Until candidate.16 such a change was told in words alone, so a program "
         'could not find it. (6) The notes on Terminal-Bench 4.1 and AutomationBench give no scores or token counts of other '
         'people, and the guess of how much a model writes for a task of AutomationBench comes from a run here.'),
    }
    keep = ('changes',)
    d = {k: v if k in keep else words(v) for k, v in d.items()}

    # Sentences that were true of candidate.16 and are not of v0.1, or that repeated figures of other people.
    c = d['components']
    def sub(name, key, a, b):
        assert a in c[name][key], (name, key, a)
        c[name][key] = c[name][key].replace(a, b)
    sub('mrcr', 'why_diagnostic', 'It is shown in the standard and full tiers, and', 'It is an extra since v0.1, and')
    sub(
        'mrcr',
        'note',
        ('The Complete tier asks batches 1 and 2 and the full tier all four; the Standard tier does not ask it, and a batch run '
         'asks it only when it is named.'),
        ('No tier asks it since v0.1: it is an extra, on 24, 48 or all 98 conversations, and a batch run asks it only when it is'
         ' named.'),
    )
    sub('bfcl_single', 'note', 'asked in every tier until candidate.4', 'asked in every tier until candidate.4 of v1.0')
    c['terminal_bench_4']['note'] = cut(
        c['terminal_bench_4']['note'],
        'Published scores, under easier conditions,',
        'The citation snapshot of',
        ('Its tasks are written to take an expert hours, so under about 25B expect no task to pass. That is a judgement: nothing'
         ' was measured here. '),
    )
    d['extension']['components']['terminal_bench_4']['why'] = ('each task is written to take an expert hours, so a smaller model is expected to pass none. That is a judgement: nothing '
     'was measured here')
    c['automation_bench']['tokens_guess'] = 12000
    c['automation_bench']['tokens_guess_is_a_guess'] = ('it comes from one run here: a 4B model wrote 148,000 tokens for 12 tasks on 24 December 2026, which says little about '
     'another model')
    for name, one in c.items():
        spec = harness[one['harness']]
        held = {'harness_lock_sha256': spec['lock_sha256']}
        if not one.get('agent'):
            panel = (next((t['panels'][name] for t in d['tiers'].values() if name in t['panels']), None)
             or d['on_request'].get(name, {}).get('panel')
             or list(d['on_request'][name]['panels'].values())[0])
            held['scoring_version'] = scoring.version(lane.load_panel(panel)['benchmark'])
        if name in ('tau2_retail', 'scicode'):
            held['reasoning_history'] = {'tau2_retail': 'all', 'scicode': 'none'}[name]
        one['asked_with'] = held

    # Two tiers in place of three, with the same panels.
    old = d['tiers']
    complete = dict(old['standard']['panels'])
    complete.pop('mrcr')
    d['tiers'] = {
        'standard': {
            'for': ('A first look in hours: batch 1 of GPQA Diamond, MMLU-Pro, IFBench and LiveCodeBench. Its index is an estimate: it '
             'holds no tool use. It tells the ends of a field apart, not neighbours.'),
            'panels': old['quick']['panels'],
        },
        'complete': {
            'for': 'Every counted benchmark, tool use included, on the first two or three batches of each. For comparing models.',
            'panels': complete,
        },
    }

    # The batches, reply limits and minutes under the new names.
    b = d['batches']
    b['first_tier'], b['larger_tier'] = ('standard', 'complete')
    b['tiers'] = ('Standard is batch 1 of each benchmark it asks, Complete the first two or three batches (`complete` below). The later '
     'batches are asked with `run --tier standard --batch N`.')
    for one in b['components'].values():
        one['complete'] = one.pop('standard')
    b['components']['mrcr']['complete'] = 0
    b['not_batched'] = ("The extension's tasks, BBEH mini, SciCode and the other extras have no batches, but for OpenAI MRCR. AutomationBench "
     'cannot have any: its harness takes a seed and a number of tasks for each domain, not which tasks.')
    r = d['reply_limits']
    r['by_tier'] = {'standard': r['by_tier']['quick'], 'complete': r['by_tier']['standard']}
    r['tiers'] = r['tiers'].replace(
        ('quick asks with 8,192 and 32,768 tokens, standard with 8,192, 32,768 and 65,536, full with every doubling up to the '
         "benchmark's last limit."),
        'Standard asks with 8,192 and 32,768 tokens, Complete with 8,192, 32,768 and 65,536.',
    )
    assert 'Complete with' in r['tiers']
    r['minutes']['standard'] = r['minutes'].pop('quick')

    # What can be asked on request, and the extras to choose from.
    q = d['on_request']
    q['mrcr'] = {
        'panels': {'24': 'mrcr-8needle-32k-24-v1', '48': 'mrcr-8needle-32k-48-v1', '98': 'mrcr-8needle-32k-v1'},
        'flag': '--mrcr CONVERSATIONS',
        'help': 'An extra: also run OpenAI MRCR on 24, 48 or 98 conversations of 16K to 32K tokens. Shown beside the index, never counted.',
    }
    q['bbeh_mini'] = {
        'panels': {'23': 'bbeh-mini-23-v1', '115': 'bbeh-mini-115-v1'},
        'flag': '--bbeh-mini QUESTIONS',
        'help': 'An extra: also run BBEH mini on 23 or 115 questions. Shown beside the index, never counted.',
    }
    q['scicode'] = {
        'panels': {'6': 'scicode-6-v1', '20': 'scicode-20-v1'},
        'flag': '--scicode PROBLEMS',
        'help': 'An extra: also run SciCode on 6 or 20 problems. Shown beside the index, never counted. Needs Docker.',
    }
    d['extras'] = {
        'what': ('What a person can add to either tier. Each has a number of its own beside the index and never moves it. Pick with '
         '--extras NAME or NAME=SIZE, several with commas between them. Without a size the smallest is asked.'),
        'choose': [
            {
                'component': 'mrcr',
                'answers': 'Can it find and repeat one passage in a conversation of 16K to 32K tokens?',
                'seen': ('24 conversations: 22 minutes, a 4B model on one RTX 3090. 48: 15 minutes, a 30B mixture-of-experts model on '
                 'one RTX 5090.'),
                'needs': '',
            },
            {
                'component': 'bbeh_mini',
                'answers': 'How does it do on long puzzles that current models mostly fail?',
                'seen': ("23 questions: 20 minutes, a 4B model on one RTX 3090, with replies of at most 16,384 tokens, half of today's "
                 'last limit. 115: not measured.'),
                'needs': '',
            },
            {
                'component': 'scicode',
                'answers': 'Can it write research code, step on step?',
                'seen': '6 problems: 19 minutes, a 4B model on one RTX 3090. 20: not measured.',
                'needs': 'Docker',
            },
            {
                'component': 'bfcl_single',
                'answers': ('Does it call the right function for one request? A check that tool calls work at all: it does not tell models '
                 'apart.'),
                'seen': '40 requests: 3 minutes, a 4B model on one RTX 3090.',
                'needs': '',
            },
            {
                'component': 'automation_bench',
                'answers': 'Can it finish a business task across several apps?',
                'seen': '12 tasks: 24 minutes, a 4B model on one RTX 4090. 30 and 102: not measured.',
                'needs': 'Python 3.13 and a C++ compiler',
            },
            {
                'component': 'terminal_bench',
                'answers': "Can it work in a terminal until a task's own tests pass? For models from about 8B on.",
                'seen': "not measured here as a whole sample. By the tasks' own limits, hours to most of a day.",
                'needs': 'Linux on x86_64 with Docker',
            },
            {
                'component': 'terminal_bench_4',
                'answers': 'The same on harder tasks. For models from about 25B on.',
                'seen': 'not measured here',
                'needs': 'Linux on x86_64 with Docker, and 60 GB of free disk',
            },
        ],
    }
    d['known_limits'][4] = ('No run of this definition exists yet. Its times for the Standard tier come from eight quick runs of candidate.8 and '
     'candidate.9, two small models on one RTX 4090. One whole run asked what Complete counts: a 30B mixture-of-experts model on'
     ' an RTX 5090, in 6 hours and 20 minutes with OpenAI MRCR and 8 questions at once.')
    d['known_limits'].append(
        ('Standard and Complete stop at other last reply limits (32,768 and 65,536 tokens), so a Standard run cannot be made '
         'into a Complete one by asking only what is missing: every benchmark is asked again.'),
    )

    # The order a reader wants: what it is, then the parts, then the details.
    order = [
        'schema_version',
        'index',
        'state',
        'succeeds',
        'what_it_answers',
        'protocol',
        'aggregation',
        'changes',
        'citation_count',
        'categories',
        'components',
        'tiers',
        'extras',
        'batches',
    ]
    d = {k: d[k] for k in order + [k for k in d if k not in order]}
    return with_stable_ids(d) if stable_ids else d


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFINITIONS / "capability-index-v1.0-candidate.16.json", help="the definition it goes on from")
    parser.add_argument("--harnesses", type=Path, default=ROOT / "runtime/public_harness/harnesses.json", help="the harness locks")
    parser.add_argument("--stable-ids", action="store_true", help="make the draft whose tiers keep candidate.16's ids and carry new names")
    parser.add_argument("--output", type=Path, help="the file to write, or to check. Default: the draft's own file")
    parser.add_argument("--check", action="store_true", help="write nothing, and exit 1 if the file differs")
    args = parser.parse_args(argv)
    args.output = args.output or DEFINITIONS / ("capability-index-v0.1%s.json" % ("-stable-ids" if args.stable_ids else ""))
    found = build(json.loads(args.source.read_text(encoding="utf-8")), json.loads(args.harnesses.read_text(encoding="utf-8"))["harnesses"], args.stable_ids)
    made = (json.dumps(found, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    if args.check:
        same = args.output.is_file() and args.output.read_bytes() == made
        print("%s is %swhat this script writes" % (args.output.name, "" if same else "not "))
        return 0 if same else 1
    args.output.write_bytes(made)
    print("wrote %s" % args.output.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
