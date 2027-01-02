#!/usr/bin/env python3
"""Make the definitions of index v0.2 and v0.2.1, and the two drafts before them, from the definition of candidate.16.

  python3 scripts/make_capability_index_draft.py --v0.2          # writes runtime/capability_index/capability-index-v0.2.json
  python3 scripts/make_capability_index_draft.py --v0.2.1        # writes capability-index-v0.2.1.json, from v0.2's own file
  python3 scripts/make_capability_index_draft.py                 # writes capability-index-v0.1.json
  python3 scripts/make_capability_index_draft.py --stable-ids    # writes capability-index-v0.1-stable-ids.json
  python3 scripts/make_capability_index_draft.py --check         # exit 1 if the file is not what this script writes

The first stores its tiers as `standard` and `complete`. The second keeps candidate.16's stored ids, `quick` and `standard`, and
gives each the name that a person reads, and types after --tier-name: Standard and Complete. Runs exist under it, so it stays as it is.

v0.2 is the second draft with one reply limit for both tiers, every question asked once. It is frozen: its name never points to another file.
capability-index-v0.2.json.sha256 beside it holds its digest, and a test holds the file to it. This script stays as the record of how
the file was made. A change, also one of a harness lock or a scoring version, is a new name with a file of its own.

v0.2.1 is v0.2 for the model files where InferGrade could not establish the maker's sampler settings. It says with which settings those are
asked (`settings_without_a_maker`), and is v0.2 in everything else (`without_a_maker` has every place where it is not).
"""
from __future__ import annotations

import argparse
import hashlib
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


SINGLE_LIMIT = 32768
ESCALATED = ("The reply limit is the first one: a reply that ran out is asked again with the next limit of the run's tier, at most "
             "reply_limit_escalates_to. See reply_limits.")
ONCE = "Every question is asked once, with a reply limit of 32,768 tokens. See reply_limits."
OF_THE_GROUP = "of the local reference group"


def frozen(d):
    """v0.2, from the draft with stable ids. One reply limit in place of several, the sentences that go with it, and no figure of other people.

    No panel, batch, weight, category, floor, grader or pin is touched."""
    def sub(at, key, a, b):
        assert at[key].count(a) == 1, (key, a)
        at[key] = at[key].replace(a, b)

    d['index'], d['state'] = 'capability-index-v0.2', 'released'
    d = {key: value for pair in d.items() for key, value in ([pair, ('name', 'Capability index v0.2')] if pair[0] == 'index' else [pair])}
    d['changes'] = {'v0.2': (
        'Against the draft capability-index-v0.1-stable-ids, single-reply questions are asked once, with one reply limit of 32,768 tokens in both tiers, where the draft asked again with a larger limit what '
        'ran out, and a model is asked at the highest reasoning effort that its maker documents, where the draft left that to the chat template. Conversations keep their own limit: tau2 retail, which '
        'Complete counts, is 36 conversations at 8,192 tokens a reply. Against capability-index-v1.0-candidate.16 all that is new too, and its tiers quick and standard, which keep those ids, are called '
        'Standard and Complete, Complete no longer asks OpenAI MRCR, which was never counted, and there is no full tier: its further questions are later batches, and what it only showed is among the extras.')}

    # How a model is asked to think. The code does exactly this (`capability_index.asked_to_think`).
    d = {key: value for pair in d.items() for key, value in ([pair, ('reasoning', {
        'asked_at': 'highest',
        'what': 'A model is asked at the highest reasoning effort that it supports, as its maker documents it. The setup of a run records the level, the levels there are and the link to the page that names '
                'them. A model that has only thinking on and off is asked with thinking on, and a model that does not think as it is. Where nobody has declared the levels of a model, it is asked with thinking '
                "on at the default of its chat template, and the setup says so.",
        'set_by': "The level is an option of the model's server that Runner starts (--reasoning-effort). Before the first question that server has to show, in a prompt that it renders, that the chat template took "
                  'the level. Each request says whether thinking is on (enable_thinking), and names no level.',
        'off': 'Thinking off (--thinking off) is another way of asking, with a name of its own, and so is a lower level. Where the maker names other sampler settings for it, those are used. Runs at different levels are never pooled. A run from before levels were recorded was '
               "asked at the template's default, at a level that is not recorded, and is pooled with none that records one.",
        'cut_off': 'A reply that runs out at the reply limit is graded by the harness as it stands. How many did is reported beside the score of every benchmark, and for single-reply questions how many of them '
                   'were still thinking and how many were answering.',
        'not_for': "The extension's agent tasks are asked at the default of the chat template: no level can be set there."})] if pair[0] == 'protocol' else [pair])}

    # One limit for every benchmark whose limit went up. The others are many replies for one item, and keep the limit of one reply that they had.
    c = d['components']
    for one in c.values():
        if one.pop('reply_limit_escalates_to', None):
            one['reply_limit_tokens'] = SINGLE_LIMIT
            sub(one, 'note', ESCALATED, ONCE)
    sub(c['ifbench'], 'note', 'is not what the benchmark measures, which is why the limit escalates.', 'is not what the benchmark measures, which is why the limit is not a small one.')
    sub(c['mrcr'], 'note', 'Its ceiling is 32,768 and not 65,536: a conversation already takes', 'A conversation alone takes')
    sub(c['bbeh_mini'], 'note', 'Its ceiling is 32,768: at a fixed 16,384 one small model had 32 of 46 replies cut off, and a reply that never ends costs every limit on the way.',
        'At a fixed 16,384 one small model had 32 of 46 replies cut off.')
    sub(next(one for one in d['extras']['choose'] if one['component'] == 'bbeh_mini'), 'seen', "half of today's last limit", "half of today's limit")
    # The limit named there cannot be the one that this median came from: it is longer than the limit. candidate.5 said it without a number.
    sub(c['ifbench'], 'tokens_guess_is_a_guess', 'at a fixed limit of 8,192 that cut off', 'at a limit that cut off')
    # MRCR has been an extra since the drafts, whose name this file does not use.
    sub(c['mrcr'], 'why_diagnostic', 'an extra since v0.1', 'an extra since v0.2')
    sub(c['mrcr'], 'note', 'No tier asks it since v0.1', 'No tier asks it since v0.2')

    # Figures of other people, which the drafts still had.
    sub(c['mmlu_pro'], 'note', "The larger open models' cards report 85 to 86%, so it has less room at the top than GPQA Diamond",
        "By their cards the larger open models are nearer its top, so it has less room there than GPQA Diamond")
    sub(c['tau2_retail'], 'note', "found this benchmark's grader disagreeing with experts on 11 of 112 conversations. Google reports 86% for a 31B model on retail alone, so the largest open models are near its top.",
        "found this benchmark's grader disagreeing with experts on some conversations. By their makers' reports the largest open models are near its top.")
    sub(c['tau2_retail'], 'shown_below_that_because', 'a 1.7B model passed 10 of 12 where a 35B model passed 6, and a published item-response fit gives it about a tenth of the information of the Standard tier.',
        'a 1.7B model passed 10 of 12 where a 35B model passed 6.')
    sub(c['bfcl_single'], 'why_diagnostic', "On the benchmark's own list a 1.7B model has 83% of the classic single requests and the best model 91%",
        "On the benchmark's own list a very small model is close to the best one on the classic single requests")

    sub(d['batches'], 'pooled', 'every reply limit it was asked with, in order, and the context at the last one', 'the reply limit, the context of a question')
    sub(d['batches'], 'pooled', 'the sampler, what the sampling counts as', 'the level of reasoning, the sampler, what the sampling counts as')
    sub(d['batches'], 'pooled', 'got its own earlier reasoning back, ', 'got its own earlier reasoning back, for LiveCodeBench the kind of sandbox, ')
    sub(d['batches'], 'pooled', 'A run asked once with the last limit and one that reached it by smaller limits are two setups.',
        'How many questions were asked at once, how much memory the machine had, and whether the benchmarks shared one queue (--one-queue) decide only when '
        'a question is asked, so runs that differ in them are one setup. A run of an earlier definition that asked again what ran out is another setup.')

    r, before = {}, d['reply_limits']
    r['asked_once'] = (
        'Every single-reply question is asked once, with 32,768 tokens for its reply, in both tiers. Nothing is asked again because it ran out. One counted benchmark is another case: tau2 retail in '
        'Complete is 36 conversations, and each reply in them has 8,192 tokens. A conversation is many replies. So are the other extras of that kind, which keep the limits they had: BFCL multi-turn, AutomationBench and '
        "the agent tasks 8,192 tokens a reply, and SciCode 16,384 a step. OpenAI MRCR and BBEH mini, whose last limit was 32,768 already, are asked with it from the start. "
        '`--reply-limit COMPONENT=TOKENS` asks one benchmark with another limit, which is another measurement.')
    r['why'] = (
        "A reply limit decides a thinking model's score. One 4B model on the first 50 GPQA Diamond questions scored 48.0% at 8,192 tokens, 56.0% at 16,384 and 62.0% at 32,768, "
        'with 24, 19 and 12 replies running out, and every reply that had ended at a smaller limit was the same under the larger one.')
    r['why_one_limit'] = (
        'Two runs of one model have to be asked alike, whatever machine they ran on. Asking again what ran out draws a second reply for those questions alone, which can favour shorter replies, and how '
        'much is not measured. So a run that asks again and one that asks once are two measurements, and which of the two a run was hung on the free memory of the machine that day. '
        'Asking again also saves no tokens. A reply that ends costs the same under any limit, and one that ran out is written again from its first token. On one real run '
        '(50 GPQA Diamond questions, 24 replies ran out at 8,192 and 19 at 16,384) about 508,000 tokens were written twice, and in the run under `observed` 16,384 tokens ended 4 of the 22 replies that '
        '8,192 had not, and cost 31 minutes. On the questions under `observed`, 8,192 then 32,768 writes about 880,000 tokens and one asking at 32,768 about 700,000: worked out from that run\'s counts '
        "and the fixed limits' before it, taking 4,000 tokens for a reply that ended under 8,192 and the midpoint for one that ended between two limits. Neither was run. What a small first limit "
        'did buy is more questions at once where memory is short.')
    r['seconds_a_question'], r['time'] = before['seconds_a_question'], before['time']
    r['cost'] = '`plan` prints the most that each tier can write, which is every reply running to its limit, beside what earlier runs of the model wrote.'
    sub(before, 'at_once', "The context is each benchmark's own.", 'The context is the same for every benchmark that is asked several at once: 40,960 tokens, which is the reply limit and room for the question.')
    r['at_once'] = before['at_once'][:before['at_once'].index(' The first limit asks as many')] + (
        ' On a Mac two steps decide. Its free memory gives a ceiling, the most places that fit. Below that ceiling Runner takes the number at which this server wrote fastest in a short timing of texts of its own, '
        'which are part of no benchmark, are not graded and enter no score. Each place has the context for a reply of full length from the start. A machine that holds few such places asks fewer at once, and still '
        'every question once with the same limit.')
    r['report'] = before['report']
    r['by_tier'] = {tier: {'limits': [SINGLE_LIMIT], **{key: one[key] for key in ('most_at_once', 'sampling_on_card')}} for tier, one in before['by_tier'].items()}
    r['observed'], r['tokens_a_second'], r['minutes'] = before['observed'], before['tokens_a_second'], before['minutes']
    sub(r['observed'], 'what', 'The first real run of candidate.6:', 'What asking again cost, a historical measurement: the first real run of candidate.6, which still did,')
    sub(r['minutes'], 'how', 'The benchmarks of the first run under `runs`.', 'Historical measurements, all on one RTX 4090 with 24 GB: whole runs of the same questions under candidate.8 and candidate.9, with two '
        'small models at the default of their chat templates. The minutes of each benchmark are of the first run under `runs`.')
    sub(d['extras'], 'what', 'Without a size the smallest is asked.', 'Without a size the smallest is asked. The times under `seen` are historical measurements of single runs under earlier candidates, with the model and card named there.')
    d['reply_limits'] = r

    d['retirement'] = (
        'A component stops being counted when it no longer tells models apart (the strongest models ' + OF_THE_GROUP + ' above 90%, or its small and large models within a few points), when it is no longer cited '
        '(citation_count holds the last count and its date), or when its questions are known to be in training data. The local reference group is a documented list of models that a person can run on their own '
        'machine. Each review writes down that list, the scores that it rests on and where they come from. A decision to retire a component takes effect only in a new version of the index, never inside this one. '
        'The component then stays as a diagnostic for one version, so old and new numbers can be set side by side.')
    sub(d['admission'], 1, 'the best models clearly below the top', 'the best models ' + OF_THE_GROUP + ' (see retirement) clearly below the top')
    limits = d['known_limits']
    sub(limits, 4, 'No run of this definition exists yet. Its times for the Standard tier come from eight quick runs of candidate.8 and candidate.9, two small models on one RTX 4090.',
        'The times in this file for the Standard tier come from eight runs of the same questions under candidate.8 and candidate.9, two small models on one RTX 4090.')
    assert limits[5].startswith('Standard and Complete stop at other last reply limits')
    sub(limits, 1, 'Pooling batches narrows it, and not to nothing: see batches.limit.', 'Pooling batches usually narrows it, does not have to, and never to nothing: see batches.limit.')
    sub(d['batches'], 'limit', 'New questions do not remove that, so more batches narrow an interval and never to nothing.',
        'New questions do not remove that. More batches usually make an interval narrower, but one that scores far from the others can make it wider, and none brings it to nothing.')
    limits[5] = (
        'The questions of a Standard run are batch 1 of what Complete asks of the four benchmarks that both have, under the same reply limit. So only what is missing has to be asked for a Complete index: '
        '`migrate RUN --tier-name complete` names the later batches and tau2 retail, and `pool` reports them with the Standard run as one index. The folder of the Standard run itself is not continued as a Complete run.')
    limits.append(
        "LiveCodeBench's own test runner executes a program inside the process that holds the expected outputs and records the result, so a program could in principle pass its problem without solving it, and no "
        'independent regrade has checked the grades. The score counts, and this stands beside it.')

    # What each tier is for. The intervals are the report's own arithmetic, and are examples.
    d['tiers']['quick']['for'] = (
        'Batch 1 of GPQA Diamond, MMLU-Pro, IFBench and LiveCodeBench: 160 questions, in hours. An estimate for broad comparisons, because it asks no tool use. Examples of its 95% interval, for a model that scores 50% '
        'on each of the four: 41.5 to 58.5 with one batch, 43.8 to 56.2 with two, 44.9 to 55.1 with three. So models that lie far apart can be told apart by it, and close ones often cannot.')
    d['tiers']['standard']['for'] = (
        'Every counted benchmark: the first two or three batches of the four that Standard asks, and tau2 retail, 36 conversations at 8,192 tokens a reply. It covers tool use, which Standard does not, so the two indexes are of '
        'different things and are not compared as one number.')
    return d


def without_a_maker(d, sha256):
    """v0.2.1 from v0.2, whose file has this digest. Five places differ: the two names, what it goes back to, what it answers, and the one added rule."""
    d = dict(d, index="capability-index-v0.2.1", name="Capability index v0.2.1",
             what_it_answers="How capable is this model file on the kinds of work people use local models for, run with the settings that the file itself names, or with the defaults of the llama-server build that Runner pins where it names no usable ones? "
                             "For files where InferGrade could not establish the maker's settings from the available records.")
    added = {
        "succeeds": {"based_on": {"index": "capability-index-v0.2", "sha256": sha256}},
        "protocol": {"settings_without_a_maker": {
            "rule": "v1",
            "what": "For a model file where InferGrade could not establish the maker's sampler settings from the available records. Which files those are is what the settings rule says (schemas/settings_rule/v1, its steps S3 and S4). "
                    "A file whose maker's settings are established is not asked under this index: it is asked under capability-index-v0.2.",
            "steps": {
                "S3": {"outcome": "file_header", "mark": "file_settings",
                       "what": "The file's own header names usable settings (general.sampling.*, with a temperature), and nobody has established that its publisher is the model's maker. "
                               "The model is asked with those settings. A setting that the header does not name is switched off."},
                "S4": {"outcome": "default", "mark": "default_settings",
                       "what": "InferGrade could not establish the maker's settings, and the file's header names no usable settings: a header that names some and no temperature names none that are used. "
                               "The model is asked with the defaults of the llama-server build that Runner pins. They are taken from a reviewed record of that very build's defaults. Without such a record no file is asked this way."}},
            "sent": "Every setting is sent with each request, also one that is switched off and one that is the server's default. So a later change of a server's defaults changes no run.",
            "recorded": "The setup of a run records the step, and for each setting where it came from: file_header, default, or off. With a server's defaults it also records the build and the digest of their record.",
            "never_a_reference": "Such a run carries the mark of its step and is never a reference result. It is never pooled with a run of capability-index-v0.2, and never compared with one as the same measurement. "
                                 "The name of the protocol, reference_v1, is that of the mode in which questions are asked, and says nothing else."}}}
    return {name: value for key, one in d.items() for name, value in ((key, one), *added.get(key, {}).items())}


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
    parser.add_argument("--v0.2", dest="v02", action="store_true", help="make v0.2, which is frozen: for --check and --output")
    parser.add_argument("--v0.2.1", dest="v021", action="store_true", help="make v0.2.1, which is v0.2 for files without their maker's settings: for --check and --output")
    parser.add_argument("--output", type=Path, help="the file to write, or to check. Default: the draft's own file")
    parser.add_argument("--check", action="store_true", help="write nothing, and exit 1 if the file differs")
    args = parser.parse_args(argv)
    args.output = args.output or DEFINITIONS / ("capability-index-v0.%s.json" % ("2.1" if args.v021 else "2" if args.v02 else "1-stable-ids" if args.stable_ids else "1"))
    if args.v021:
        before = (DEFINITIONS / "capability-index-v0.2.json").read_bytes()
        found = without_a_maker(json.loads(before), hashlib.sha256(before).hexdigest())
    elif args.v02:  # from the draft as its file is, so that a later change of a harness lock makes no other file under this name
        found = frozen(json.loads((DEFINITIONS / "capability-index-v0.1-stable-ids.json").read_text(encoding="utf-8")))
    else:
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
