"""Experimental: batches of the capability index, and one report pooled over several run folders of one setup.

A batch is a stretch of a benchmark's fixed order, of the size of the quick tier's panel. Batch 1 is the quick tier's
panel, and the next short run of the same setup asks batch 2: other questions, not the same ones again and not a fresh
random sample. Runs of one setup are then reported together, each question counted once, so that the interval narrows
as batches are added. Two models that asked the same batch are still compared question by question.

Since capability-index-v1.0-candidate.6 the index's definition names the batches of each benchmark (`batches`), and its
tiers are numbers of batches. For an older definition they are read off its quick and full tiers, as the prototype did.
See "Add to a run in batches" in docs/capability-index.md. Nothing here asks a model.
`infergrade.capability_index` calls it for `run --batch` and for `pool`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from infergrade import llama_cpp_builds
from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_tau2 as tau2
from infergrade import split_model
from infergrade.paths import runner_root

# The name of a pooled report's format. candidate_1, after prototype_1: runs are pooled by each benchmark's scoring version where the
# lane records one, and by the digest of the lane's code only where it does not; a benchmark that counts only from a number of
# questions on (tau2 retail) is counted in a pool that holds that many; a row says how its replies used the reply limits; and
# `rounds` names the runs that asked a batch again with another seed. A run that asked a batch has no format name of its own any
# more: from the run's candidate_7 on, `batch` is part of every report.
POOL_VERSION = "infergrade.capability_index_pool.candidate_1"
FIRST, WHOLE = "quick", "full"  # the tier whose panels are batch 1, and the tier whose panels hold every question of a benchmark. A definition can name another first tier
FAR = 3.0  # a run this many standard errors from the other runs of its setup is said: with ten batches chance does that about once in forty pools
NOT_MADE = ("its panel for batch %d is not made yet: it needs figures from the benchmark's own data, which only a machine with "
            "this benchmark's harness prepared can take (scripts/capability_index_panels.py)")
# What two runs may differ in and still be pooled: none of it changes what a model is asked or how its replies are drawn.
POOLED_ALL_THE_SAME = ("machine", "seed", "at once", "one queue", "where sampling ran", "Runner", "lane code")
# What a run's setup calls its server where it is no pinned build. Every such server has this name, so its files say which it is.
CUSTOM_SERVER = "given by --server-binary"
# What a row's sampling counts as when two runs are matched (`sampling.counts_as`). None, for partly on the card or unknown, matches nothing.
AS_THE_PROCESSOR, CARD_NOT_PLAIN = "as_the_processor", "card_sampler_not_plain"
# How a definition can order a benchmark's questions for its batches.
OWN_ORDER, FIRST_THEN_HASH, WITHIN_STRATA = "the_panels_own", "first_then_by_hash", "within_strata"
# What every pooled report says in one line: the band narrows with batches, and not to nothing.
NOT_TO_NOTHING = ("More batches usually narrow an interval, and never to nothing: one setup asked the same questions twice changed 14 to 23% of its grades, "
                  "and new questions do not remove that.")


def bounds(total: int, size: int) -> List[Tuple[int, int]]:
    """Where each batch begins and ends in a benchmark's order. What is left after the last whole batch is a batch of its own
    when it is at least half a batch, and otherwise belongs to the last one: 198 by 50 gives 50, 50, 50, 48, and 98 by 24 gives 24, 24, 24, 26."""
    whole, rest = divmod(total, size)
    count = max(1, whole + (1 if rest * 2 >= size and whole else 0)) if rest else whole
    return [(number * size, total if number == count - 1 else (number + 1) * size) for number in range(count)]


def stem(whole: str) -> str:
    """gpqa-diamond-198-v1 is gpqa-diamond, and its second batch is gpqa-diamond-batch-2-v1."""
    return re.sub(r"(-\d+)?-v1$", "", whole)


def order(first: Sequence[Any], whole: Sequence[Any], name: str) -> List[Any]:
    """Every question of a benchmark in the order its batches follow.

    Where the quick panel is the start of the complete panel's own fixed order, that order. Where it is a draw of its own, as
    IFBench's 30 are, those questions first, so that every quick run so far is batch 1, and then the rest by a hash of each id.
    """
    if list(whole[:len(first)]) == list(first):
        return list(whole)
    kept = set(first)
    rest = [item for item in whole if item not in kept]
    return list(first) + sorted(rest, key=lambda item: hashlib.sha256(("%s-batches-v1:%s" % (name, item)).encode()).hexdigest())


def within_strata(items: Sequence[Any], strata: Sequence[Any], name: str) -> List[Any]:
    """Every question of a benchmark that has categories, in an order of which every stretch holds each category by its share.

    Inside a category the questions are ranked by a hash of their id. A question's place in the whole order is how far
    through its own category it stands, so a batch of a quarter of the questions holds a quarter of each category, to
    within one question. A panel that is ordered by category would give batches of one category each: BFCL single-turn's
    gave 70, 13, 40 and 27% where the whole panel scored 37.5%.
    """
    def rank(item: Any) -> str:
        return hashlib.sha256(("%s-batches-v1:%s" % (name, item)).encode()).hexdigest()

    groups: Dict[Any, List[Any]] = {}
    for item, stratum in zip(items, strata):
        groups.setdefault(stratum, []).append(item)
    placed = [((place + 0.5) / len(members), rank(item), item) for members in groups.values() for place, item in enumerate(sorted(members, key=rank))]
    return [item for _, _, item in sorted(placed, key=lambda one: one[:2])]


def plan(tiers: Mapping[str, Mapping[str, str]], declared: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """For each benchmark that has batches: its first and its complete panel, and the questions of every batch.

    `declared` is the `batches` of an index's definition, which names for each benchmark the complete panel, the panel of
    batch 1, the size of a batch and the order. Without it (a definition up to candidate.5) a benchmark has batches when the
    quick tier asks it and the full tier holds all of it.
    """
    found: Dict[str, Dict[str, Any]] = {}
    for component, one in ((declared or {}).get("components") or {}).items():
        whole = lane.load_panel(one["whole"])
        every, name = whole["item_ids"], one.get("stem") or stem(one["whole"])
        if one["order"] == WITHIN_STRATA:
            ranked = within_strata(every, whole["strata"], name)
        elif one["order"] == FIRST_THEN_HASH:
            ranked = order(lane.load_panel(one["first"])["item_ids"], every, name)
        else:
            ranked = list(every)
        found[component] = {"first": one["first"], "whole": one["whole"], "stem": name, "size": one["size"], "questions": len(every), "order": one["order"],
                            "batches": [ranked[start:end] for start, end in bounds(len(every), one["size"])]}
    for component, first in tiers.get(FIRST, {}).items() if declared is None else ():
        whole = tiers.get(WHOLE, {}).get(component)
        if not whole or whole == first:
            continue
        mine, every = lane.load_panel(first)["item_ids"], lane.load_panel(whole)["item_ids"]
        if not set(mine) < set(every):
            continue
        ranked = order(mine, every, stem(whole))
        found[component] = {"first": first, "whole": whole, "size": len(mine), "questions": len(every),
                            "batches": [ranked[start:end] for start, end in bounds(len(every), len(mine))]}
    return found


def panel_of(one: Mapping[str, Any], number: int) -> str:
    return one["first"] if number == 1 else "%s-batch-%d-v1" % (one.get("stem") or stem(one["whole"]), number)


def is_made(panel: str) -> bool:
    return (runner_root() / "runtime/public_harness/panels" / (panel + ".json")).is_file()


def covers(one: Mapping[str, Any], panel: str) -> Optional[List[int]]:
    """The batches that a panel asks, when it asks whole batches and nothing else: [1] for the quick panel, [1, 2] for GPQA
    Diamond's standard panel, every batch for the complete one. None for a panel that cuts across batches, as ifbench-100-v1 does."""
    try:
        asked = set(lane.load_panel(panel)["item_ids"])
    except lane.HarnessError:
        return None
    held = [number for number, items in enumerate(one["batches"], 1) if set(items) <= asked]
    return held if held and sum(len(one["batches"][number - 1]) for number in held) == len(asked) else None


def asked(tiers: Mapping[str, Mapping[str, str]], number: int, already: Optional[Mapping[str, Mapping[int, str]]] = None,
          declared: Optional[Mapping[str, Any]] = None, also: Sequence[str] = ()) -> Tuple[Dict[str, str], Dict[str, str]]:
    """What batch `number` asks: a panel for each benchmark that has one, and for each that is left out the reason.

    A batch run asks the benchmarks of the quick tier. `also` names benchmarks with batches that the quick tier does not ask
    and that this run asks all the same: MRCR, when it is named. `already` names, for a benchmark, the batches that finished
    runs of this setup hold and the folder of each: such a batch is not asked a second time.
    """
    panels: Dict[str, str] = {}
    gone: Dict[str, str] = {}
    batches, first = plan(tiers, declared), tiers[(declared or {}).get("first_tier", FIRST)]
    for component in [*first, *(name for name in also if name in batches and name not in first)]:
        one = batches.get(component)
        if one is None:
            gone[component] = "it has no batches"
        elif number > len(one["batches"]):
            gone[component] = "all %d of its questions are in batches 1 to %d" % (one["questions"], len(one["batches"]))
        elif number in (already or {}).get(component, {}):
            gone[component] = "%s holds batch %d of it for this setup" % (already[component][number], number)
        elif not is_made(panel_of(one, number)):
            gone[component] = NOT_MADE % number
        else:
            panels[component] = panel_of(one, number)
    return panels, gone


def parsed(word: Optional[str]) -> Optional[Any]:
    """--batch takes a number from 1 on, or the word next."""
    if word is None or word == "next":
        return word
    if not str(word).isdigit() or int(word) < 1:
        raise ValueError("--batch takes a number from 1 on, or next")
    return int(word)


def counts_as(ran_on: Optional[str], sent: Optional[Mapping[str, Any]]) -> Optional[str]:
    """How a run's sampling counts when it is matched with another's, from where it ran and the sampler settings that were sent.

    With a plain sampler the card was seen to follow the processor: 9 of 10 replies the same one at a time, 1.4 index points apart.
    LFM3 1.7B, with a top-k and a penalty, scored about 7 points more on the card, so such a run is a kind of its own.
    """
    if ran_on == card_sampling.PROCESSOR:
        return AS_THE_PROCESSOR
    if ran_on != card_sampling.CARD or not sent:
        return None
    return AS_THE_PROCESSOR if card_sampling.plain_sampler(sent) else CARD_NOT_PLAIN


def sampled_alike(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two rows of a benchmark are known to have sampled alike, by what their sampling counts as."""
    first, second = ((row.get("sampling") or {}).get("counts_as") for row in (one, other))
    return first == second and first is not None


# The levels at which a model is asked to think that are no word of its maker's: the setup's `reasoning.level` holds one of these or a maker's.
OFF, ON, NO_THINKING, TEMPLATES_OWN, ALWAYS = "off", "on", "does_not_think", "the_templates_default", "always_thinks"
LEVEL_NOT_RECORDED = "the template's default, level not recorded"  # of every run before capability-index-v0.2, and of the indexes before it


def level_of(setup: Mapping[str, Any]) -> Optional[str]:
    return (setup.get("reasoning") or {}).get("level")


def level_words(level: Optional[str]) -> str:
    """A run's level for a reader. None is a run from before levels were recorded."""
    return {ON: "thinking on", OFF: "thinking off", NO_THINKING: "a model that does not think", ALWAYS: "a model that always thinks", TEMPLATES_OWN: "thinking on at the template's default, its levels not declared",
            None: "thinking on at %s" % LEVEL_NOT_RECORDED}.get(level, "thinking at %s effort" % level)


def way_asked(queued: Any, setup: Mapping[str, Any]) -> str:
    """How a benchmark was asked, as far as that keeps two runs apart: in one queue with others, or by itself.

    In an index whose tier asks every question once (`asked_once` in the setup) a queue is no other way. The harness, the request, the context, the
    limit and the grading are then the same with it and without it. Only when the server gets a question, and beside which others, is not, as with
    another number at once, which keeps no runs apart either."""
    return "in one queue" if queued and not setup.get("asked_once") else "by itself"


def queued_alike(one: Mapping[str, Any], other: Mapping[str, Any], setups: Sequence[Mapping[str, Any]] = ({}, {})) -> bool:
    """Whether two rows of a benchmark were both asked in one queue with other benchmarks, or both by themselves. `setups` are their runs'.

    Up to the drafts of v0.2 the two kinds are kept apart, in a pool and in a comparison: there a queue also decided whether a question was asked
    again, and with which context. `way_asked` says what holds since."""
    return way_asked(one.get("one_queue"), setups[0]) == way_asked(other.get("one_queue"), setups[1])


def place_words(row: Mapping[str, Any]) -> str:
    found = row.get("sampling") or {}
    return card_sampling._PLACES.get(found.get("ran_on"), "in a place that is not recorded") + (
        " with a sampler that is not plain" if found.get("counts_as") == CARD_NOT_PLAIN else "")


def at_once_of(row: Mapping[str, Any]) -> List[int]:
    """How many questions at once a row's benchmark was asked with: one number, or one for each reply limit that was asked, in order."""
    rungs = [rung["at_once"] for rung in (row.get("escalation") or {}).get("rungs") or [] if rung.get("at_once") and rung.get("asked")]
    return rungs or [row.get("slots") or 1]


def planned_limits(setup: Mapping[str, Any], name: str) -> List[Any]:
    """The reply limits that a run's setup says one benchmark is asked with, in order: one, or the first and each larger one
    that a reply that ran out is asked again with. A setup from before the limits were listed names the last and the factor.
    What a run was asked with in the end is in its row (`reply_limits_asked`): a run may ask once with the last limit alone."""
    first, last, rule = (setup.get("reply_limits") or {}).get(name), (setup.get("reply_ceilings") or {}).get(name), setup.get("escalation") or {}
    if not last or not first or not rule.get("by_the_lane"):
        return [first]
    if name in (setup.get("reply_ladders") or {}):
        return list(setup["reply_ladders"][name])
    steps = [first]
    while steps[-1] * rule.get("factor", 2) < last:
        steps.append(steps[-1] * rule.get("factor", 2))
    return steps + [last]


def limits_count_as(row: Optional[Mapping[str, Any]], planned: Sequence[Any]) -> Any:
    """The last reply limit, which a reply could run to. A row says it (`reply_limits_count_as`), and until there is one the setup.

    It does not make two runs alike: they are matched by every limit they were asked with, in order (`reply_limits_asked`). Where only
    what ran out at 8,192 tokens is drawn again, a reply gets one more chance to be short, and that can raise a score."""
    return (row or {}).get("reply_limits_count_as") or planned[-1]


def limits_words(steps: Optional[Sequence[Any]]) -> str:
    """"32,768", or "8,192 then 32,768" for a run that asked again what ran out, or "not recorded"."""
    return "not recorded" if steps is None else " then ".join("none" if step is None else format(step, ",") for step in steps)


def limits_path(identity: Mapping[str, Any]) -> Optional[List[Any]]:
    """Every reply limit a benchmark was asked with, in order, by its lane's record. One limit where nothing is asked again.

    None where the lane asked again what ran out and its record does not say with which limits: no list, or one that does not begin at its
    first limit, rise, and end at its ceiling. Such a run's own score stands, and it is matched with no other run, not even one like it."""
    first, rungs = (identity.get("limits") or {}).get("output_tokens_per_item"), identity.get("escalation") or {}
    if not rungs.get("escalates"):
        return [first]
    steps, ceiling = rungs.get("limits"), rungs.get("ceiling_tokens")
    if not isinstance(steps, list) or not steps or not all(isinstance(step, int) and not isinstance(step, bool) for step in steps):
        return None
    if steps[0] != first or any(lower >= higher for lower, higher in zip(steps, steps[1:])) or ceiling not in (None, steps[-1]):
        return None
    return list(steps)


DEFINED = "definition"  # the index that the run was asked under, by the name and the digest that the run itself recorded. What a report was read with since says nothing of it
FROM = "settings from"  # where the settings of a file without its maker's are from: the step, the origin of each, and the record of a server's defaults. None for every other run
CACHE = "KV cache"  # its types change what is computed. By the server's log, so a folder without one does not record it, and then it is alike only with another that does not
# What of a setup holds for a whole run, whichever benchmarks it asked, by the names of `setup_of`. The rest is a benchmark's own: its limit, context, tools and scoring version.
RUN_WIDE = (DEFINED, "mode", "sampler", FROM, "sampling counts", "asked", "reasoning", "server build", CACHE)


def asked_by(setup: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The definition that a run was asked under, by its own record: `index` and `sha256`. None where it does not hold both, and nothing else is taken for it."""
    held = setup.get("definition") or {}
    return {"index": held["index"], "sha256": held["sha256"]} if held.get("index") and held.get("sha256") else None


def cache_of_a_run(by_benchmark: Mapping[str, Any]) -> Tuple[Any, List[str]]:
    """(the types of a run's KV cache, the benchmarks that have no word on theirs), from what each benchmark's own server showed. `pool`, `compare`, `--batch next` and a report's
    reader all take it from here.

    Each benchmark has a server of its own, so what one shows says nothing of another. Where some show the types, the benchmarks that do not are named: their scores go with no
    other run's. Where none does, the types are None, which is alike only with another run that shows none. Where two differ, they are both, which is alike with no single one."""
    shown = {digest(one): one for one in by_benchmark.values() if one}
    if not shown:
        return None, []
    return next(iter(shown.values())) if len(shown) == 1 else {"differ": [shown[key] for key in sorted(shown)]}, [name for name, one in by_benchmark.items() if not one]


def _cache_words(one: Any) -> str:
    if one and "differ" in one:
        return "differs between its benchmarks: %s" % " and ".join(_cache_words(each) for each in one["differ"])
    return "keys %s, values %s" % (one.get("k"), one.get("v")) if one else "not recorded"


def recorded_setup(setup: Mapping[str, Any]) -> Dict[str, Any]:
    """The run-wide part of a setup (`RUN_WIDE`) by the run folder's own record, before a benchmark's record is read: by the very function that reads one, `setup_of`.
    `server build` is None where the record names no server. The types of the KV cache are there only where the setup has a word on them, which can be that they are not recorded."""
    place = card_sampling.CARD if (setup.get("sampling_on_card") or {}).get("asked") else card_sampling.PROCESSOR
    ran = (setup.get("server_build") or {}).get("ran") or {}  # a report's setup has both digests, a folder's own record that of the program
    server = {"binary_sha256": setup.get("server_sha256") or ran.get("server_sha256"), "beside_binary_sha256": setup.get("beside_binary_sha256") or ran.get("beside_binary_sha256")}
    whole = setup_of({"server": server, "one_queue": setup.get("one_queue")}, setup, {}, counts_as(place, setup["model"].get("sampler_sent")))
    return {**{name: whole[name] for name in RUN_WIDE if name not in (DEFINED, CACHE)}, DEFINED: asked_by(setup), "server build": whole["server build"] if setup.get("runtime") else None, **({CACHE: cache_of_a_run(setup["kv_cache_by_benchmark"])[0]} if "kv_cache_by_benchmark" in setup else {CACHE: setup["kv_cache"]} if "kv_cache" in setup else {})}


def run_wide_apart(one: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    """The names of what differs between two runs' run-wide setups. `pool`, `compare` and `--batch next` all go by this. A server that one side does not name is no difference, and neither is a
    KV cache of which one side has no word yet. One that a finished run did not record is another than one that is known."""
    def apart(mine: Any, theirs: Any, name: str) -> bool:
        if name == "server build":
            if mine is None or theirs is None:
                return False
            if isinstance(mine, dict) and isinstance(theirs, dict):
                return any(None not in (mine.get(key), theirs.get(key)) and mine.get(key) != theirs.get(key) for key in {*mine, *theirs})
        return bool(mine != theirs) and not (name == CACHE and not (CACHE in one and CACHE in other))
    return [name for name in RUN_WIDE if apart(one.get(name), other.get(name), name)]


def _limits_apart(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    return any(planned_limits(one, name) != planned_limits(other, name) for name in one.get("reply_limits", {}) if name in other.get("reply_limits", {}))


def same_run_setup(one: Mapping[str, Any], other: Mapping[str, Any]) -> bool:
    """Whether two run folders hold the same setup, as far as their own records say before anything is asked: the model by its label, all that holds for a whole run
    (`run_wide_apart`), and the reply limits of each benchmark that both name, in order. `pool` checks more, from what the lane recorded of each run."""
    return one["model"]["label"] == other["model"]["label"] and not run_wide_apart(recorded_setup(one), recorded_setup(other)) and not _limits_apart(one, other)


def other_setup(mine: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    """What keeps a run of this model from being a batch of this setup, by what `same_run_setup` holds the two to, in words about the other run."""
    theirs = recorded_setup(other)
    words = {DEFINED: "asked under %s" % (theirs[DEFINED]["index"] if theirs[DEFINED] else "an index that it does not record"), "mode": "another mode", "sampler": "another sampler", FROM: "settings from another place", "sampling counts": "sampled in another way", "asked": theirs["asked"], "reasoning": level_words(level_of(other)), "server build": "another server",
             CACHE: "its KV cache is not recorded" if theirs.get(CACHE) is None else "another KV cache"}
    apart = run_wide_apart(recorded_setup(mine), theirs)
    return [words[name] for name in (DEFINED, "reasoning", "sampler", FROM, "mode", "asked", "sampling counts", "server build", CACHE) if name in apart] + (["other reply limits"] if _limits_apart(mine, other) else [])


def held_here(folders: Path, setup: Mapping[str, Any], tiers: Mapping[str, Mapping[str, str]], finished: Callable[[Path], Sequence[str]],
              skip: Optional[Path] = None, declared: Optional[Mapping[str, Any]] = None, round_: int = 1, recorded: Callable[[Path, Mapping[str, Any]], Mapping[str, Any]] = lambda folder, setup: setup) -> Dict[str, Dict[int, str]]:
    """The batches that the run folders in `folders` hold for this setup, with a score: for each benchmark, batch number to folder name.
    `skip` is this run's own folder: what it holds already is continued, and is no reason to leave anything out. `round_` is
    which asking of the batches is looked for: 1 for the first, 2 for the runs that asked them again with another seed. `recorded` adds to a folder's setup what its files show."""
    found: Dict[str, Dict[int, str]] = {}
    batches = plan(tiers, declared)
    for saved in sorted(folders.glob("*/index-run.json")) if folders.is_dir() else ():
        if skip is not None and saved.parent.resolve() == skip:
            continue
        try:
            other = recorded(saved.parent, json.loads(saved.read_text(encoding="utf-8"))["setup"])
            if not same_run_setup(setup, other) or other.get("round", 1) != round_:
                continue
            unknown = cache_of_a_run(other.get("kv_cache_by_benchmark") or {})[1]  # `pool` would not take their scores, so they are still to be asked
            done = [name for name in finished(saved.parent) if name not in unknown]
            for component, panel in other["panels"].items():
                for number in (covers(batches[component], panel) or ()) if component in batches and component in done else ():
                    found.setdefault(component, {}).setdefault(number, saved.parent.name)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue  # not a run folder that this version reads
    return found


def next_number(tiers: Mapping[str, Mapping[str, str]], already: Mapping[str, Mapping[int, str]], declared: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """The lowest batch of which something can still be asked here: a benchmark has it, its panel is made, and no finished run of
    this setup holds it. None when there is none."""
    batches = plan(tiers, declared)
    for number in range(1, max((len(one["batches"]) for one in batches.values()), default=0) + 1):
        if asked(tiers, number, already, declared)[0]:
            return number
    return None


def described(tiers: Mapping[str, Mapping[str, str]], number: int, panels: Mapping[str, str], declared: Optional[Mapping[str, Any]] = None,
              round_: int = 1, first_name: Optional[str] = None) -> Dict[str, Any]:
    """What a run's report says of its batch: for each benchmark asked, which of its questions these are."""
    batches, parts = plan(tiers, declared), {}
    for component, panel in panels.items():
        one = batches.get(component)
        if one is None or panel != panel_of(one, number):
            continue
        start = sum(len(items) for items in one["batches"][:number - 1])
        parts[component] = {"batch": number, "of": len(one["batches"]), "first_question": start + 1, "last_question": start + len(one["batches"][number - 1]),
                            "of_questions": one["questions"], "whole": one["whole"]}
    again = "" if round_ == 1 else " This is asking %d of these batches, with another seed: the same questions, answered anew." % round_
    return {"number": number, "round": round_, "components": parts,
            "words": "Batch %d of each benchmark: questions that the batches before it did not ask. Batch 1 is the %s tier's panel. "
                     "`pool` reports the batches of one setup together.%s" % (number, first_name or (declared or {}).get("first_tier", FIRST), again)}


# One report over several run folders ---------------------------------------------------------------------

def build_of(runtime: Any) -> Any:
    """llama-cpp-b13368-linux-x86_64-cuda and llama-cpp-b13368-macos-aarch64-metal are one build of the server for two machines."""
    found = re.search(r"\bb\d+\b", str(runtime or ""))
    return found.group(0) if found else runtime


_SHA256 = re.compile(r"[0-9a-f]{64}")


def programs_of(identity: Mapping[str, Any]) -> Tuple[Any, Any]:
    """The digests of the llama-server that asked a benchmark and of the libraries beside it, from the benchmark's own record. An agent's record has them elsewhere."""
    server = identity.get("server") or (identity.get("request") or {}).get("server") or {}
    return server.get("binary_sha256"), server.get("beside_binary_sha256") or identity.get("beside_binary_sha256")


def runtime_of(identity: Mapping[str, Any], setup: Mapping[str, Any]) -> Any:
    """Which server asked a benchmark: by the two digests in its own record, and by the setup's word only where those name no pinned build.

    A folder's setup is no proof. llama-server is the same file in several builds, and an earlier version of this command wrote the build of the day
    into a finished folder that was opened again. A setup that names an archive of the table while the record has other programs is not believed."""
    programs, said = programs_of(identity), setup.get("runtime")
    found = llama_cpp_builds.by_programs(*programs)
    if found:
        return said if build_of(said) == build_of(found) else found
    return CUSTOM_SERVER if None not in programs and llama_cpp_builds.programs_of(said) else said


def server_of(identity: Mapping[str, Any], setup: Mapping[str, Any]) -> Any:
    """The build of a pinned server, the same on two machines. For one given by --server-binary, its file and the libraries beside it."""
    runtime = runtime_of(identity, setup)
    if runtime != CUSTOM_SERVER:
        return build_of(runtime)
    return dict(zip(("custom binary", "libraries"), programs_of(identity)))


def server_in_doubt(identity: Mapping[str, Any], setup: Mapping[str, Any]) -> Optional[str]:
    """Why it is not known which server given by --server-binary a benchmark was asked with, or None."""
    if runtime_of(identity, setup) != CUSTOM_SERVER:
        return None
    held = server_of(identity, setup)
    if not all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in held.values()):
        return "its server was %s, and its record does not hold the digests of that file and the libraries beside it" % CUSTOM_SERVER
    if setup.get("server_sha256") not in (None, held["custom binary"]):
        return "its records name two servers %s (%s and %s)" % (CUSTOM_SERVER, _short(setup["server_sha256"]), _short(held["custom binary"]))
    return None


def settings_from(setup: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Where a run's settings are from, by its own record (capability_index_file_settings). Two runs with the same numbers from two places, or from two records of a server's defaults, are
    two setups. None for a run under any other index, which records nothing of it."""
    held = setup.get("settings_rule")
    return {name: held.get(name) for name in ("rule", "step", "origins", "defaults")} if held else None


def setup_of(identity: Mapping[str, Any], setup: Mapping[str, Any], spec: Mapping[str, Any], sampling: Optional[str] = None) -> Dict[str, Any]:
    """What one benchmark's run was asked with, as far as it decides how a reply comes out: two runs are pooled only if all of it is the same.

    From the lane's own record of the run, the folder's record of its setup, and `sampling`, what its sampling counts as.
    Left out on purpose: the panel, which is what differs between batches; the seed, the machine and how many questions were asked at
    once, which change single replies and are named beside the pool; ports, time budgets and the model's label.

    How a benchmark is scored is its scoring version: a number kept by hand for each benchmark, which changes only when a change
    to the lane can move a score. The digest of the lane's code changes with every edit, so it decides only for a run from
    before the lane recorded a scoring version, and is otherwise kept beside the pooled runs for whoever audits them.
    """
    generation = {name: value for name, value in (identity.get("generation") or {}).items() if name not in ("seed", "timeout")}
    harness = {name: value for name, value in (identity.get("harness") or {}).items() if name != "epochs"}
    if harness.get("generate") == {}:  # tau2 retail with the harness's own default, which comes to the same as a run that passed "all"
        harness["generate"] = {tau2.HISTORY: tau2.RESOLVES_TO}
    model, runner, rungs = setup.get("model") or {}, identity.get("runner") or {}, identity.get("escalation") or {}
    scored = runner.get("scoring_version")
    # A run with escalating limits asked again, with a larger limit and as much more context, what ran out. Two runs are matched by every limit they were
    # asked with, in order, and the context at the last one: a run that drew again only what ran out is another measurement than one that asked once.
    first, context = (identity.get("limits") or {}).get("output_tokens_per_item"), (identity.get("server") or {}).get("context_tokens")
    last = (rungs.get("ceiling_tokens") or (rungs.get("limits") or [None])[-1] or first) if rungs.get("escalates") else first
    return {"model file": split_model.identity_of(identity.get("model")) or split_model.identity_of(model),
            "mode": identity.get("protocol") or setup.get("protocol"),
            "sampler": ((identity.get("sampler") or model.get("sampler") or {}).get("settings")),
            FROM: settings_from(setup),
            "request settings": generation or None,
            "sampling counts": sampling,
            "reply limits": limits_path(identity),
            "asked": way_asked(identity.get("one_queue"), setup),
            "reasoning": level_of(setup) or LEVEL_NOT_RECORDED,
            "context": context + last - first if context and last and first else context,
            "benchmark tools": harness or None,
            "where the model's programs ran": identity.get("model_code"),
            "scoring version": scored,
            "lane code": None if scored is not None else runner.get("lane_sha256"),
            "server build": server_of(identity, setup),
            "customer": setup.get("customer") if spec.get("needs_customer") else None}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _short(value: Any) -> str:
    text = format(value, ",") if type(value) is int else value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return "none" if value is None else split_model.shown(text) if text.startswith("infergrade.split_manifest.") else text if len(text) <= 40 else text[:16] + "..."


def _two(mine: Any, theirs: Any) -> str:
    """Two values that differ, so that a reader sees in what: whole where both are short, else the part around the first place where they part."""
    whole = [json.dumps(value, sort_keys=True) if value is not None and type(value) is not int and not isinstance(value, str) else _short(value) if not isinstance(value, str) else value for value in (mine, theirs)]
    if max(map(len, whole)) <= 40:
        return "%s and %s" % tuple(whole)
    at = next((place for place, (one, other) in enumerate(zip(*whole)) if one != other), min(map(len, whole)))
    start = 0 if at < 16 else at - 8
    return "%s and %s" % tuple("%s%s%s" % ("..." if start else "", text[start:start + (16 if not start else 32)], "..." if len(text) > start + (16 if not start else 32) else "") for text in whole)


def _apart(mine: Any, theirs: Any, path: str) -> List[str]:
    """Where two values differ, each place by its whole name: inside a part that both have as an object, only what differs in it."""
    if isinstance(mine, dict) and isinstance(theirs, dict):
        return [told for key in sorted({*mine, *theirs}) if mine.get(key) != theirs.get(key) for told in _apart(mine.get(key), theirs.get(key), "%s.%s" % (path, key))]
    return ["%s: %s" % (path, _two(mine, theirs))]


def history_sent(held: Mapping[str, Any]) -> Any:
    """From a row's `reasoning_history`: "all" or "none". The harness's own default counts as what it comes to."""
    return held.get("resolves_to") or held.get("sent")


HISTORY_WORDS = {"all": "sent back", "none": "not sent back"}  # the model's own earlier reasoning, with each request of a conversation
_HISTORY_BECAUSE = {"the_template_keeps_earlier_thinking": "the model's template keeps it", "the_template_does_not": "the model's template does not keep it",
                    "the_server_did_not_say": "the server did not say whether the model's template keeps it", "the_context_would_not_hold_it": "the context would not hold it"}


def reasoning_history_words(rows: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Whether the model got its earlier reasoning back, for each benchmark that has the choice, with the reason where it is recorded. None without any."""
    told = []
    for row in rows:
        held = row.get("reasoning_history")
        if held:
            why = "the benchmark tool's own default" if held["sent"] == "harness_default" else _HISTORY_BECAUSE.get(held["because"])
            told.append("%s for %s%s" % (HISTORY_WORDS[history_sent(held)], row["name"], " (%s)" % why if why else ""))
    return "; ".join(told) or None


def differs_in(one: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    """In which parts two setups differ, each with both values. Inside a part that has parts of its own, the ones that differ are named."""
    found = []
    for name in one:
        mine, theirs = one[name], other.get(name)
        if mine == theirs:
            continue
        if name == "reply limits":
            found.append("%s (%s; %s tokens)" % (name, limits_words(mine), limits_words(theirs or [None])))
        elif name == CACHE:
            found.append("%s (%s)" % (name, "; ".join(map(_cache_words, (mine, theirs)))))
        elif isinstance(mine, dict) and isinstance(theirs, dict):
            inside = sorted(key for key in {*mine, *theirs} if mine.get(key) != theirs.get(key))
            sent = [(part.get("generate") or {}).get("reasoning_history", "none") for part in (mine, theirs)]
            if name == "benchmark tools" and sent[0] != sent[1]:
                found.append("the model's own earlier reasoning (%s and %s)" % tuple(HISTORY_WORDS.get(value, value) for value in sent))
                inside.remove("generate")
            if inside:
                found.append("%s (%s)" % (name, "; ".join(told for key in inside for told in _apart(mine.get(key), theirs.get(key), key))))
        else:
            found.append("%s (%s)" % (name, _two(mine, theirs)))
    return found


def _mean_and_spread(values: Sequence[float]) -> Tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, (math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1) if len(values) > 1 else 0.0)


def distance(mine: Sequence[float], others: Sequence[float]) -> Optional[float]:
    """How far one run's score lies from the other runs' of its setup, in standard errors of that difference (Welch)."""
    if len(mine) < 2 or len(others) < 2:
        return None
    (a, spread_a), (b, spread_b) = _mean_and_spread(mine), _mean_and_spread(others)
    error = math.sqrt(spread_a / len(mine) + spread_b / len(others))
    return (a - b) / error if error > 1e-12 else None


def _replies(folder: Path, component: str) -> str:
    """What tells one asking of a benchmark from another: the lane's report of it, byte for byte (`_copies`)."""
    return hashlib.sha256((folder / "runs" / component / "report.json").read_bytes()).hexdigest()


IN_DOUBT = ("regrade_differs", "regrade_contradicted")


def _as_regraded(rows: Sequence[Tuple[str, Mapping[str, Any]]]) -> Dict[str, Mapping[str, Any]]:
    """For each set of replies, by its digest, the row whose regrade counts for every copy of it. A regrade is about the replies and not about a folder: one that differs goes before
    all others, and one that agrees before none at all. So no name and no size of a folder decides whether a doubt is seen."""
    found: Dict[str, Mapping[str, Any]] = {}

    def weight(row: Mapping[str, Any]) -> int:
        doubted = any(why["reason"] in IN_DOUBT for why in row.get("not_verified") or [])
        return 3 if row.get("disputed") else 2 if doubted else 1 if row.get("verified") else 0
    for replies, row in rows:
        if replies not in found or weight(row) > weight(found[replies]):
            found[replies] = row
    return found


def _copies(folders: Sequence[Path], names: Sequence[str], scored: Sequence[Sequence[str]]) -> Dict[Tuple[str, str], str]:
    """The scores that are another named folder's very replies, as in a folder that was copied: (run, benchmark) to the run that stands for them. `scored` has each run's benchmarks with a score.

    By the lane's report of each benchmark, byte for byte. It is written when the last question is answered and never after, and holds every item's result and when each attempt
    began and how long it took: a copy has the same one, and a run that asked anew has another, also with the same seed and score. The folder's own record says nothing here,
    since every later `run` on the folder writes it again. Of folders that share replies the one with more scores stands for them, then the first by name."""
    first: Dict[Tuple[str, str], str] = {}
    found: Dict[Tuple[str, str], str] = {}
    for _, name, folder, held in sorted((-len(held), name, folder, held) for name, folder, held in zip(names, folders, scored)):
        for component in held:
            kept = first.setdefault((component, _replies(folder, component)), name)
            if kept != name:
                found[name, component] = kept
    return found


def _limit_by_hand(index: Any, component: str, summary: Mapping[str, Any], asked: Sequence[Any]) -> Optional[str]:
    """Whether a benchmark was asked with the reply limits of the index that its run was asked under, or with one given by hand, in words. None where nothing tells.

    A limit given by hand for one benchmark makes the whole run another setup than the index's: a pool of it with other benchmarks at the index's own limits is of no setup."""
    own, by_hand = "the index's own", "%s tokens for a benchmark" % limits_words(list(asked))
    setup, known = summary["setup"], (summary.get("asked_under") or {}).get("index") == index.INDEX
    steps = index.definition.ladder(index.DEFINITION, component, setup["tier"]) if known else []
    if known and list(asked) in (list(steps), [steps[-1]]):  # also where a line named the very number
        return own
    if "overrides" in setup:
        return by_hand if any(one["name"] == "reply_limit" and component in one["value"] for one in setup["overrides"]) else own
    return by_hand if known and not setup.get("escalation") and component in index.TIERS.get(setup["tier"], {}) else None  # what the tier does not ask has limits that it does not name


def _whole_run(entries: Sequence[Mapping[str, Any]], one_limit: bool) -> Tuple[Dict[str, Any], List[str]]:
    """(the run-wide setup of one run by its benchmarks' own records, what of it they do not agree on)."""
    found: Dict[str, Any] = {}
    mixed: List[str] = []
    for name in RUN_WIDE:
        values = {digest(one["setup"][name]): one["setup"][name] for one in entries}
        if name == "sampling counts" and len(values) > 1:  # a benchmark with tools samples on the processor also where the others do on the card
            values = {"": CARD_NOT_PLAIN}
        if len(values) > 1:
            mixed.append("%s (%s)" % (name, _two(*list(values.values())[:2])))
        found[name] = next(iter(values.values()), None)
    sent = {digest(value): value for value in ({key: one["generation"].get(key) for key in ("temperature", "extra_body")} for one in entries if one["generation"].get("extra_body")) if value}
    found["request settings"] = next(iter(sent.values())) if len(sent) == 1 else None
    limits = sorted({one["by_hand"] for one in entries if one["by_hand"]})
    found["reply limits by hand"] = ", ".join(limits) or None
    # Where every question is asked once, all benchmarks that are asked several at once share one context: the room beside the reply limit is the run's.
    room = {one["setup"]["context"] - one["setup"]["reply limits"][-1] for one in entries if one_limit and not one["one_at_a_time"] and one["setup"]["context"] and one["setup"]["reply limits"][-1]}
    found["context beside the reply limit"] = room.pop() if len(room) == 1 else None
    return found, mixed


def _one_setup_each(names: Sequence[str], wide: Mapping[str, Mapping[str, Any]]) -> List[List[str]]:
    """The runs by their run-wide setup, each set in the order named. What a record does not say parts two runs only where others show that it can be two things."""
    sets: Dict[str, List[str]] = {}
    for name in names:
        sets.setdefault(digest({key: wide[name][key] for key in RUN_WIDE if key != "sampling counts"}), []).append(name)
    found = list(sets.values())
    for key in ("sampling counts", "request settings", "reply limits by hand", "context beside the reply limit"):
        parted: List[List[str]] = []
        for one in found:
            held: Dict[Optional[str], List[str]] = {}
            for name in one:
                held.setdefault(None if wide[name][key] is None else digest(wide[name][key]), []).append(name)
            parted += [one] if len(set(held) - {None}) < 2 else list(held.values())
        found = parted
    return found


def _differs(one: Mapping[str, Any], other: Mapping[str, Any]) -> List[str]:
    return differs_in({key: value for key, value in one.items() if key in RUN_WIDE or None not in (value, other.get(key))}, other)  # beside those, what one record does not say is no difference


def _alike(entries: Sequence[Dict[str, Any]], whole: bool) -> List[Dict[str, Any]]:
    """Of one benchmark's scores the ones that are pooled: the largest set asked and graded alike (`setup_of`), of two such sets the one with more questions, and of two alike in
    that too the one whose run comes first by name. Where nothing is pooled in the end (`whole` false) the first named stands."""
    sets: Dict[str, List[Dict[str, Any]]] = {}
    for one in entries:
        sets.setdefault(digest(one["setup"]), []).append(one)
    if not sets:
        return []
    return list(sets.values())[0] if not whole else min(sets.values(), key=lambda held: (-len(held), -sum(one["row"]["questions"] for one in held), min(one["run"] for one in held)))


def pooled(folders: Sequence[Path], index: Any) -> Dict[str, Any]:
    """Several run folders of one setup as one report: each question counts once, whichever run asked it.

    `index` is the index run's module, which reads each folder as `report` would. Folders of two model files or two modes are
    refused, whatever they asked: an index is one model's. Beyond that the runs have to be of one setup as a whole, also where they asked different benchmarks: the largest set of
    runs that agree on it is pooled, in whatever order they are named, and two sets of one size are refused (`tied`). Within that set each benchmark is held to its own part of the setup.
    What is left out is named with the parts that differ, and so is a run without a counted score. Nothing is written into the folders.
    """
    summaries = [(folder, index.read_run(folder)) for folder in folders]
    names = [folder.name for folder in folders]
    if len(set(names)) != len(names):  # as a worker's runs, which all lie in a folder `index`: what tells them apart, as in a comparison
        names = index.run_names(folders, [summary for _, summary in summaries])
    for what, held in (("model file", [split_model.identity_of(summary["setup"]["model"]) for _, summary in summaries]), ("mode", [summary["setup"].get("protocol") for _, summary in summaries])):
        for name, value in zip(names, held):
            if not value:
                raise index.IndexError_("%s does not record its %s, so it cannot be pooled" % (name, what))
            if value != held[0]:
                raise index.IndexError_("%s and %s are runs of another %s (%s and %s). A pooled index is one model's in one mode" % (names[0], name, what, _short(held[0]), _short(value)))
    batches = plan(index.TIERS, index.DEFINITION.get("batches"))
    components: List[Dict[str, Any]] = []
    separated: List[Dict[str, Any]] = []
    entries: List[Dict[str, Any]] = []  # every score that could be pooled, in the order of the index and then of the names
    copies = _copies(folders, names, [[row["component"] for row in summary["components"] if row["score"] is not None] for _, summary in summaries])
    unshown = {name: cache_of_a_run({row["component"]: (row.get("server") or {}).get("kv_cache") for row in summary["components"] if row["score"] is not None})[1] for name, (_, summary) in zip(names, summaries)}
    for component, spec in index.COMPONENTS.items():
        rows = {name: row for name, (_, summary) in zip(names, summaries) for row in summary["components"] if row["component"] == component}
        replies = {name: _replies(folder, component) for name, folder in zip(names, folders) if name in rows and rows[name]["score"] is not None}
        regraded = _as_regraded([(replies[name], rows[name]) for name in replies])
        for name, (folder, summary) in zip(names, summaries):
            if name not in rows:
                continue
            row = regraded[replies[name]] if name in replies else rows[name]
            about = {"run": name, "component": component, "name": spec["name"]}
            if spec.get("agent"):
                separated.append({**about, "why": "its tasks are not pooled in this prototype"})
                continue
            if row["score"] is None or not (row["counted"] or row["diagnostic"]):  # a score that is only shown is pooled too, and stays shown
                why = row.get("problem") or row.get("why_not_counted") or "it has no score there"
                separated.append({**about, "why": "it has no counted score there: %s" % why})
                continue
            if row.get("disputed"):  # also where it was only shown for its few questions: more of them do not settle a grade
                separated.append({**about, "why": "its grades are in doubt, so it is not counted: %s" % next(
                    why["words"] for why in row["not_verified"] if why["reason"] in IN_DOUBT)})
                continue
            if (name, component) in copies:  # a folder that was copied would count its replies, and itself, twice
                separated.append({**about, "why": "it is a copy of %s: the same saved replies" % copies[name, component]})
                continue
            identity = json.loads((folder / "runs" / component / "report.json").read_text(encoding="utf-8")).get("identity") or {}
            if limits_path(identity) is None:  # it is pooled with nothing
                separated.append({**about, "differs_in": ["reply limits"], "why": "it asked again what ran out, and its record does not say with which reply limits"})
                continue
            doubt = server_in_doubt(identity, summary["setup"])
            if doubt:
                separated.append({**about, "differs_in": ["server build"], "why": doubt})
                continue
            if (row.get("sampling") or {}).get("counts_as") is None:  # unknown is like nothing known, also where nobody else asked this benchmark. Its own report stands
                separated.append({**about, "differs_in": ["sampling counts"], "why": "how it sampled is not known (%s), so it is not known to be like any other run's" % place_words(row)})
                continue
            if component in unshown[name]:
                separated.append({**about, "differs_in": [CACHE], "why": "its server did not show the types of its KV cache, and those of this run's other benchmarks say nothing of it"})
                continue
            defined = asked_by(summary["setup"])
            if defined is None:
                separated.append({**about, "differs_in": [DEFINED], "why": "its own record does not say which definition of the index it was asked under"})
                continue
            key = {DEFINED: defined, **setup_of(identity, summary["setup"], spec, (row.get("sampling") or {}).get("counts_as")), CACHE: (row.get("server") or {}).get("kv_cache")}
            entries.append({"run": name, "about": about, "row": row, "setup": key, "folder": folder, "panel": row["panel"], "round": summary["setup"].get("round", 1), "one_at_a_time": bool(spec.get("one_at_a_time")),
                            "generation": identity.get("generation") or {}, "by_hand": _limit_by_hand(index, component, summary, key["reply limits"]), "lane_sha256": (identity.get("runner") or {}).get("lane_sha256"),
                            "batches": covers(batches[component], row["panel"]) if component in batches else None})
    # One setup for the whole pool, before any benchmark is filled: runs that asked different benchmarks have nothing in common by which one benchmark's check could tell them apart.
    wide = {name: _whole_run([one for one in entries if one["run"] == name], index.definition.asks_once(index.DEFINITION, summary["setup"]["tier"])) for name, (_, summary) in zip(names, summaries)}
    for name, (_, mixed) in wide.items():
        if mixed:  # one folder whose own benchmarks were asked in two ways
            separated += [{**one["about"], "differs_in": mixed, "why": "its own benchmarks were not all asked with one setup: %s" % "; ".join(mixed)} for one in entries if one["run"] == name]
    entries = [one for one in entries if not wide[one["run"]][1]]
    sets = _one_setup_each([name for name in names if any(one["run"] == name for one in entries)], {name: found for name, (found, _) in wide.items()})
    most = max(map(len, sets), default=0)
    largest = [one for one in sets if len(one) == most]
    tied = [sorted(one) for one in largest] if most > 1 and len(largest) > 1 else []
    chosen = sorted(largest[0]) if sets else []  # of single runs the first that was named, which only gives the reasons something to be about: nothing is pooled then
    for component, spec in index.COMPONENTS.items():
        here = [one for one in entries if one["about"]["component"] == component]
        members = _alike([one for one in here if one["run"] in chosen], whole=most > 1)
        for one in here:
            if one in members:
                one["points"] = index._points(one["folder"], component)
                continue
            other = next(iter(members), None)
            apart = [] if one["run"] in chosen else _differs(wide[chosen[0]][0], wide[one["run"]][0])
            told = differs_in(other["setup"], one["setup"]) if other else []
            told += [words for words in apart if words.split(" (")[0] not in {part.split(" (")[0] for part in told}]
            separated.append({**one["about"], "differs_in": told, "why": "another setup than %s: %s" % (other["run"] if other else chosen[0], "; ".join(told))})
        if not members:
            continue
        # Each question once. One that several runs asked has the mean of its points, so that it weighs no more than any other.
        groups: Dict[str, List[Tuple[float, int]]] = {}
        for member in members:
            for group, values in member["points"].items():
                groups.setdefault(group, []).append((math.fsum(values), len(values)))
        once = {group: (math.fsum(points for points, _ in found) / len(found), found[0][1]) for group, found in groups.items()}
        repeated = sum(len(found) > 1 for found in groups.values())
        mean, error = index.mean_and_error(once)
        replies = sum(count for _, count in once.values())
        if spec.get("continuous") or spec.get("clustered") or repeated:
            interval, how = index.spread_interval(mean, error, len(once)), "the spread of the %ss, with Student's t" % index.unit_of(component)
        else:
            interval, how = index.wilson(round(mean * replies), replies), "Wilson's, over all the questions pooled"
        per_group = {member["run"]: [points / count for points, count in ((math.fsum(values), len(values)) for values in member["points"].values())] for member in members}
        each = []
        for member in members:
            others = [value for run, values in per_group.items() if run != member["run"] for value in values]
            far = distance(per_group[member["run"]], others)
            each.append({"run": member["run"], "panel": member["panel"], "batches": member["batches"], "round": member["round"], "questions": member["row"]["questions"],
                         "at_once": at_once_of(member["row"]), "reply_limits_asked": member["row"].get("reply_limits_asked"), "sampling_ran_on": (member["row"].get("sampling") or {}).get("ran_on"),
                         "score": member["row"]["score"], "interval": member["row"].get("interval"), "empty_replies": member["row"].get("empty_replies"), "lane_sha256": member["lane_sha256"],
                         "standard_errors_from_the_others": None if far is None else round(far, 2), "far_from_the_others": far is not None and abs(far) >= FAR})
        whole = batches.get(component)
        held = sorted({number for member in members for number in member["batches"] or ()})
        first = members[0]["row"]
        sampling = first.get("sampling")
        if len({one["sampling_ran_on"] for one in each}) > 1:  # runs that count as sampled alike, in two places: each run's own is in `runs`
            sampling = {"ran_on": card_sampling.BOTH, "counts_as": sampling["counts_as"], "because": None}
        # A benchmark that counts only from a number of questions on, as tau2 retail does, is shown in each short run and counted in
        # a pool that holds that many: three quick batches are, question for question, the standard tier's panel.
        few = [member["row"].get("too_few_to_count") for member in members]
        counted = first["counted"] if not any(few) else len(once) >= spec["counted_from"] and all(row.get("counted") or short for row, short in zip(
            (member["row"] for member in members), few))
        diagnostic = first["diagnostic"] if not any(few) else not counted
        budgets = [member["row"].get("reply_budget") or {} for member in members]
        answered = None if any(budget.get("reached_an_answer") is None for budget in budgets) else sum(budget["reached_an_answer"] for budget in budgets)
        asked_replies = sum(budget.get("replies") or 0 for budget in budgets)
        components.append({
            "component": component, "name": spec["name"], "category": spec["category"], "diagnostic": diagnostic, "counted": counted,
            **({"too_few_to_count": {"questions": len(once), "counted_from": spec["counted_from"]}} if any(few) and not counted else {}),
            # Over every reply of the pooled runs, so a question that two runs asked is here twice.
            "reply_budget": {"replies": asked_replies, "reached_an_answer": answered, "reached_an_answer_share": answered / asked_replies if answered is not None and asked_replies else None},
            "sampling": sampling, "score": mean, "interval": [max(0.0, interval[0]), min(1.0, interval[1])], "interval_from": how, "questions": len(once), "replies": replies,
            "asked_more_than_once": repeated, "runs": each, "setup": members[0]["setup"], "setup_sha256": digest(members[0]["setup"]),
            "batches": held or None, "of_batches": len(whole["batches"]) if whole else None, "of_questions": whole["questions"] if whole else None,
            "verified": all(member["row"].get("verified") for member in members),
            **({index.ONCE_DIFFERED: True} if any("earlier_regrade_differed_on" in member["row"] or member["row"].get("regrade") == "differs" for member in members) else {}),
            "not_verified": [{"run": member["run"], **why} for member in members for why in member["row"].get("not_verified") or []]})
    separated.sort(key=lambda one: (list(index.COMPONENTS).index(one["component"]), names.index(one["run"])))
    found = index.index_of(components)
    asked_names = {one["component"] for one in components}
    found["not_measured"] = [index.COMPONENTS[name]["name"] for name in index.expected() if name not in asked_names or not any(
        one["component"] == name and one["counted"] for one in components)]
    found["estimated"] = bool(found["not_measured"]) and found["value"] is not None
    # A run with many empty replies in a benchmark, by name: a pool of it with others would dilute the count and hide the run.
    hollow = [{"component": one["component"], "name": one["name"], "run": each["run"], "counted": one["counted"], **each["empty_replies"]}
              for one in components for each in one["runs"] if (each["empty_replies"] or {}).get("many")]
    used = [(name, summary["setup"]) for name, (_, summary) in zip(names, summaries) if any(each["run"] == name for one in components for each in one["runs"])]
    # How many at once each run really asked: one number for all its benchmarks here, or each benchmark's. The cards' memory can decide it.
    at_once = {name: {one["name"]: each["at_once"] for one in components for each in one["runs"] if each["run"] == name} for name, _ in used}
    other_number = any(len({tuple(each["at_once"]) for each in one["runs"]}) > 1 for one in components) or len({tuple(sorted(set(map(tuple, found.values())))) for found in at_once.values()}) > 1
    places = {name: {one["name"]: str(each["sampling_ran_on"]) for one in components for each in one["runs"] if each["run"] == name} for name, _ in used}
    other_place = any(len({each["sampling_ran_on"] for each in one["runs"]}) > 1 for one in components)
    varies = {"machine": [", ".join(gpu["name"] for gpu in setup["machine"].get("gpus") or []) or setup["machine"].get("chip") or setup["machine"].get("system") for _, setup in used],
              "seed": [setup.get("seed") for _, setup in used], "at once": [int(words) if words.isdigit() else words for words in (at_once_words(at_once[name]) for name, _ in used)] if other_number else [],
              "one queue": [{True: "in one queue", False: "one after another"}.get(setup.get("one_queue"), "not recorded") for _, setup in used],
              "where sampling ran": [by_benchmark(places[name]) for name, _ in used] if other_place else [],
              "Runner": [setup.get("commit") for _, setup in used],
              # For an audit: runs with one scoring version are pooled whatever the digest of the lane's code that asked them.
              "lane code": [sorted({each["lane_sha256"] for one in components for each in one["runs"] if each["run"] == name and each["lane_sha256"]}) for name, _ in used]}
    first_setup = summaries[0][1]["setup"]
    return {"version": POOL_VERSION, "experimental": True, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": {"label": first_setup["model"]["label"], **split_model.digest_field(first_setup["model"])}, "runs": names,
            "asked_under": {name: {**summary["asked_under"], "words": index.asked_under_words(summary["asked_under"])} for name, (_, summary) in zip(names, summaries)},
            "pooled_runs": [] if tied else [name for name, _ in used], **({"tied": tied} if tied else {}), **index.tiers_of_drafts(names, [summary for _, summary in summaries]), "state": index.DEFINITION["state"], "index_words": index.definition.index_words(index.DEFINITION), "index": found, "components": components, "separated": separated,
            "rounds": sorted({setup.get("round", 1) for _, setup in used}), "not_to_nothing": NOT_TO_NOTHING,
            "pooled_all_the_same": {name: values for name, values in varies.items() if len({json.dumps(value, sort_keys=True) for value in values}) > 1},
            "many_empty_replies": hollow, "many_empty_replies_words": {counted: index.empty_words([
                "%s, %s %s" % (one["run"], one["name"], index.empty_count(one)) for one in hollow if one["counted"] is (counted == "counted")])
                for counted in ("counted", "shown") if any(one["counted"] is (counted == "counted") for one in hollow)},
            "far_from_the_others": [{"component": one["component"], "name": one["name"], "run": each["run"], "standard_errors": each["standard_errors_from_the_others"]}
                                    for one in components for each in one["runs"] if each["far_from_the_others"]]}


def at_once_words(found: Mapping[str, Sequence[int]]) -> str:
    """"16", or "GPQA Diamond 14, IFBench 16 then 4" where a run's benchmarks differ or a later reply limit asked fewer."""
    words = {name: " then ".join(map(str, numbers if len(set(numbers)) > 1 else numbers[:1])) for name, numbers in found.items()}
    return by_benchmark(words)


def by_benchmark(words: Mapping[str, str]) -> str:
    """One word where it holds for every benchmark, or each benchmark's."""
    return next(iter(words.values())) if len(set(words.values())) == 1 else ", ".join("%s %s" % pair for pair in words.items())


def left_out_lines(found: Mapping[str, Any]) -> List[str]:
    """What of the named runs is not in the pool, a line for each run and reason, with the benchmarks that it holds for."""
    why: Dict[Tuple[str, str], List[str]] = {}
    for one in found["separated"]:
        why.setdefault((one["run"], one["why"]), []).append(one["name"])
    return ["  %s, %s: %s" % (run, ", ".join(names), reason) for (run, reason), names in why.items()]


def not_pooled(found: Mapping[str, Any]) -> Optional[str]:
    """Why these runs make no pool, or None: fewer than two of them are of one setup."""
    if found.get("tied"):
        return "nothing was pooled: the runs named are of %d setups with %d runs each, and nothing says which is meant: %s. Name the runs of one of them" % (
            len(found["tied"]), len(found["tied"][0]), "; ".join("%s and %s" % (", ".join(one[:-1]), one[-1]) for one in sorted(found["tied"])))
    if len(found["pooled_runs"]) >= 2:
        return None
    return "nothing was pooled: %s" % ("a pool takes two runs of one setup or more, and one was named" if len(found["runs"]) < 2 else
                                       "of the %d runs named, no two are of one setup.\n%s" % (len(found["runs"]), "\n".join(left_out_lines(found))))


def pooled_text(found: Mapping[str, Any]) -> str:
    index = found["index"]
    gone = [name for name in found["runs"] if name not in found["pooled_runs"]]
    lines = ["LEFT OUT: %s. This is a pool of the other %d runs. The reasons are below." % (", ".join(gone), len(found["pooled_runs"])), ""] if gone else []
    lines += ["InferGrade %s, pooled over %d run%s of one setup (%s, %s): measured on this model file, on the machines of these runs" % (
                 found.get("index_words") or "capability index",
                 len(found["pooled_runs"]), "" if len(found["pooled_runs"]) == 1 else "s", "experimental draft" if found.get("state") == "draft" else "experimental", index["index"]), "",
             "Model     %s  (%s...)" % (found["model"]["label"], "split manifest %s" % found["model"]["split_manifest_sha256"][:16] if "split_manifest_sha256" in found["model"] else "sha256 %s" % str(found["model"]["sha256"])[:16]),
             "Runs      %s" % ", ".join(found["pooled_runs"]),
             *(["Tiers     %s" % "; ".join("%s: %s" % pair for pair in found["tiers"].items())] if found.get("tiers") else []), ""]
    if index["value"] is None:
        lines.append("INDEX     none: no counted score could be pooled")
    else:
        lines.append("INDEX     %.1f%s  (95%% interval %.1f to %.1f, %d questions)   over every question that these runs asked, each counted once" % (
            index["value"], "*" if index.get("estimated") else " ", *index["interval"], sum(one["questions"] for one in found["components"] if one["counted"])))
        if index.get("estimated"):
            lines.append("          * Estimated: the mean of what was measured stands in for the whole. Not measured: %s" % ", ".join(index["not_measured"]))
        lines += ["          %s" % words for words in [(found.get("many_empty_replies_words") or {}).get("counted")] if words]
        lines.append("          %s" % found.get("not_to_nothing", NOT_TO_NOTHING))
    lines += ["", "%-16s %8s %7s %15s %9s %6s %-10s  %s" % ("component", "answered", "score", "95% interval", "questions", "of", "batches", "each run")]
    for one in found["components"]:
        each = " · ".join("%s %.1f%% of %d" % (run["run"], 100 * run["score"], run["questions"]) for run in one["runs"])
        reached = (one.get("reply_budget") or {}).get("reached_an_answer_share")
        short = one.get("too_few_to_count")
        lines.append("%-16s %8s %6.1f%% %6.1f to %5.1f %9d %6s %-10s  %s%s" % (
            one["name"], "-" if reached is None else "%.0f%%" % (100 * reached), 100 * one["score"], 100 * one["interval"][0], 100 * one["interval"][1],
            one["questions"], one["of_questions"] or "-", ", ".join(map(str, one["batches"] or [])) or "-", each,
            "" if one["counted"] else "   (shown, not counted: it counts from %d %ss on)" % (short["counted_from"], "question") if short else "   (shown, not counted)"))
    lines += ["", "answered: the share of these runs' replies that reached an answer. A reply that never did is graded as wrong.",
              "Compare a pooled index only with a pooled index of the same batches. Two models are compared question by question on the batches that both asked: `compare`.",
              "An interval that overlaps another model's decides nothing between the two."]
    for one in found["components"]:
        if one["asked_more_than_once"]:
            lines.append("  %s: %d of its %d questions were asked by more than one run. Each counts once, with the mean of its grades, and the interval is from %s." % (
                one["name"], one["asked_more_than_once"], one["questions"], one["interval_from"]))
    shown = (found.get("many_empty_replies_words") or {}).get("shown")
    lines += ["", "Shown, not counted. %s." % shown] if shown else []
    if found["far_from_the_others"]:
        lines += ["", "Read before using a pooled score:"]
        lines += ["  %-16s %s lies %.1f standard errors from the other runs of this setup. Batches differ by chance, but rarely by this much: "
                  "check that nothing changed between the runs that their records do not hold" % (one["name"], one["run"], abs(one["standard_errors"]))
                  for one in found["far_from_the_others"]]
    if found["separated"]:
        lines += ["", "Left out of the pool:"]
        lines += left_out_lines(found)
    if found["pooled_all_the_same"]:
        lines += ["", "These runs differ in %s, and are pooled all the same: none of it changes what a model is asked or what its replies are drawn from." % ", ".join(
            "%s (%s)" % (name, "; ".join(dict.fromkeys(str(value) if name in ("at once", "where sampling ran") else _short(value) for value in values))) for name, values in found["pooled_all_the_same"].items())]
    sampled = card_sampling.in_words(found["components"])
    if sampled:
        lines += ["", "Sampling ran %s." % sampled]
    asked_under = ["%s: %s." % (name, found["asked_under"][name]["words"]) for name in found["pooled_runs"] if found["asked_under"][name]["words"]]
    if asked_under:
        lines += ["", *asked_under]
    if len(found.get("rounds") or []) > 1:
        lines += ["", "Some of these runs asked batches again with another seed. A question that several runs asked counts once, with the mean of its grades."]
    lines += ["", "A pooled score treats the runs' questions as one sample of the benchmark and each reply as one draw of the model. Its interval is no narrower",
              "than that when most of a benchmark is covered: the questions are then nearly all of them, but each was still answered once.",
              "This report is experimental. Nothing is uploaded."]
    return "\n".join(lines) + "\n"
