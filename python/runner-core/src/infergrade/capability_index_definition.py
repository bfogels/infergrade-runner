"""The capability index as data: its categories, the benchmarks that count in each, and what every tier asks.

One file for each version of the index, in runtime/capability_index/. A version is replaced by a new file, never
edited, so a report always names a definition that still exists. `load()` reads and checks one; `tables()` gives
it in the shape the index run works with. Nothing here runs a benchmark.

What a file can say beyond the list of benchmarks, so that replacing a benchmark is a new file and not new code:
a tier may leave a counted benchmark out; a benchmark may be graded by running the model's programs (`model_code`,
which is always a sandbox); it may take its floor from its panel; it may say in words what scores its floor
(`without_the_skill`) and how published numbers of it were made (`published_differs`); it may report a second
number beside the one that counts (`also_reported`); what runs only on request has one panel or a choice of
several; and `citation_count` holds how many current model cards cite each one, with the date of the count.

Since candidate.6 a file can also say: that a benchmark counts only from a number of questions on, and is asked and
shown below that (`counted_from_questions`, and a tier's `shown`); that a reply limit is the first of several
(`reply_limit_escalates_to`, and `reply_limits` for the rule and its evidence); that one benchmark has a longer time
budget than the others (`time_budget_hours`); the batches of each benchmark, of which the tiers are numbers
(`batches`); that a benchmark of a tier can also be asked for with an option of its own, on other tasks; what the
index is known not to do yet (`known_limits`); and a count of citations by size of model, as the tool that counts
writes it.

Since candidate.7 a file can also say which reply limits each tier asks with (`reply_limits.by_tier`): a list in
place of a doubling, and whether a run may ask once with the list's last limit where the machine holds it. Since
candidate.8 also the most questions at once, where the cards' memory decides how many (`most_at_once`), and about how
long a tier takes (`minutes`). Since candidate.9 also that a tier samples on the graphics card where that works
(`sampling_on_card`), and since candidate.10 that it does so only for a model whose sampler is plain. Since candidate.12
a tier without a list of limits can say those two as well.

capability-index-v0.1 is a draft beside the candidates, chosen with `--index`. A file can say since: which tier's panels are batch 1
and which tier asks several batches (`batches.first_tier`, `batches.larger_tier`), because its tiers have other names; the `extras`
that a person can add to a tier; and for each benchmark `asked_with`, what of the harness decides its replies and grades; and
`succeeds`, the index that it goes on from. capability-index-v0.1-stable-ids is a second draft with the same content. Its tiers keep
the ids of the candidates, which are stored and sent, and each has a `name`, which a person reads and types after --tier-name.

capability-index-v0.2 is the current index, made from the second draft. Its state is `released`: its name never points to another file, and any
worker offers it. A file can say since: a `name` of the index for people; and one limit alone in a tier's `limits`. Then every question is asked
once (`asks_once`), and nothing about how it is asked is left to the machine. And `reasoning`: at which level of its thinking a model is asked.

capability-index-v0.2.1 stands beside v0.2 and does not follow it. It is v0.2 with one rule more (`settings_without_a_maker`): with which settings a model file is asked where
InferGrade could not establish its maker's. It is released too, is never the one that is asked by itself, and no run of it is taken together with one of v0.2, or set against one.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import public_harness_card_sampling as card_sampling
from .paths import runner_root
from .public_harness_documents import MAX_CONCURRENCY

ROOT = runner_root()  # the checkout, or what an installed Runner carries in its place
FOLDER = ROOT / "runtime/capability_index"
V02 = "capability-index-v0.2"
V021 = "capability-index-v0.2.1"  # v0.2 for model files without their maker's settings. It stands beside v0.2, and only a job names it
CURRENT = V02
LAST_CANDIDATE = "capability-index-v1.0-candidate.16"  # what a run folder that names no index was asked under, or an earlier candidate: they name their tiers alike
DRAFT = "capability-index-v0.1"  # asked only by name, with --index: nothing uses it by itself
DRAFT_STABLE_IDS = "capability-index-v0.1-stable-ids"  # the other way to name the same tiers, from which v0.2 was made
DRAFTS = (DRAFT, DRAFT_STABLE_IDS)
RELEASED = "released"  # a state: the file is frozen, and a worker offers it without being told to. The others are `candidate` and `draft`
# The values of a tier's `sampling_on_card`: for every model, or only for one with a plain sampler. A wish, never a condition of the run.
WHERE_IT_WORKS, WHERE_PLAIN = "where_it_works", "where_the_sampler_is_plain"
SCHEMA = "infergrade.capability_index_definition.experimental_v1"
WITHOUT_A_MAKER = "settings_without_a_maker"  # the rule that v0.2.1 has and no other definition
_STEPS = {"S3": ("file_header", "file_settings"), "S4": ("default", "default_settings")}  # the steps of settings rule v1 that it is for, each with the rule's own name for it and for its mark
ROLES = ("counted", "diagnostic")  # a diagnostic is asked and shown, and never part of the number
EXTENSION = "extension"  # a third role: asked only on request, reported as its own number beside the index, and in no category's score
_NAMES = {"reply_limit_tokens": "reply", "context_tokens": "context", "reply_limit_escalates_to": "reply_ceiling", "counted_from_questions": "counted_from",
          "time_budget_hours": "hours"}  # written out in the file, short in the code
ORDERS = ("the_panels_own", "first_then_by_hash", "within_strata")  # how a benchmark's questions are ordered for its batches (capability_index_batches)
IN_A_SANDBOX = "runs_in_a_sandbox"  # the lane's word. The index never asks for the model's programs to run on the open machine
GUESSING = "guessing"  # what scores a floor, where a benchmark says nothing else
# Words that the definitions up to candidate.4 left to the code. A later definition says them itself, for each benchmark.
_BEFORE = {"without_the_skill": {"mrcr": "repeating any one of the eight answers", "bfcl_single": "never calling a tool", "tau2_retail": "doing nothing at all"},
           "published_differs": {"ifbench": "IFBench's authors run at temperature 0",
                                 "mmlu_pro": "Inspect's MMLU-Pro uses no worked examples and another answer reader than the benchmark's authors"}}


class DefinitionError(ValueError):
    pass


def load(index: Optional[str] = None) -> Dict[str, Any]:
    index = index or CURRENT
    path = FOLDER / (index + ".json")
    if not path.is_file():
        raise DefinitionError("there is no definition of %s in %s" % (index, FOLDER))
    text = path.read_bytes()
    definition = json.loads(text)
    problem = problem_in(definition, index)
    if problem:
        raise DefinitionError("%s: %s" % (path.name, problem))
    definition["sha256"] = hashlib.sha256(text).hexdigest()
    return definition


def of_folders(folders: Sequence[Path]) -> Optional[str]:
    """The index that every one of these run folders records as the one it was asked under. None where they differ or one does not say."""
    found = set()
    for folder in folders:
        try:
            found.add(json.loads((Path(folder) / "index-run.json").read_text(encoding="utf-8"))["setup"]["definition"]["index"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    return found.pop() if len(found) == 1 else None


def reader_of(folders: Sequence[Path]) -> Optional[str]:
    """The index to read these run folders with where the line names none: their own where all were asked under one that `--index` takes, the
    last candidate where all are runs of candidates, as it was while that was the current index, and otherwise None, the current one.
    A report's file by itself is read with the index that it was made with."""
    def of_report(path: Path) -> Optional[str]:
        try:
            return str(json.loads(path.read_text(encoding="utf-8"))["index"]["index"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
    asked = [of_report(folder) if folder.is_file() else of_folders([folder]) for folder in folders]
    if len(set(asked)) == 1 and asked[0] in offered():
        return asked[0]
    return LAST_CANDIDATE if asked and all(one is None or one.startswith("capability-index-v1.0-candidate.") for one in asked) else None


def problem_in(definition: Mapping[str, Any], index: str) -> str:
    """Why this is not a usable definition, or an empty string. Every name used has to be defined in the same file."""
    if definition.get("schema_version") != SCHEMA or definition.get("index") != index:
        return "it is not the definition of %s in the format %s" % (index, SCHEMA)
    categories = [one["id"] for one in definition["categories"]]
    components = definition["components"]
    for name, one in components.items():
        if one["category"] not in categories:
            return "%s is in the category %s, which the index does not have" % (name, one["category"])
        if one["role"] == EXTENSION:  # what the extension holds: named there with what it is for, asked on request and by no tier
            if name not in (definition.get("extension") or {}).get("components", {}) or name not in definition["on_request"] or any(
                    name in tier["panels"] for tier in definition["tiers"].values()):
                return "%s is part of the extension, so the extension has to name it, it runs on request, and no tier asks it" % name
            continue
        if one["role"] not in ROLES or (one["role"] == "diagnostic") != bool(one.get("why_diagnostic")):
            return "%s has to be counted, or a diagnostic with the reason why" % name
        if not one.get("measures"):
            return "%s does not say what it measures" % name
    extension = definition.get("extension")
    if extension is not None:
        if not all(extension.get(key) for key in ("question", "what", "asked", "components")):
            return "the extension needs its question, what it is, how it is asked and its components"
        for name, one in extension["components"].items():
            if components.get(name, {}).get("role") != EXTENSION or components[name].get("benchmark") != one.get("benchmark") or not one.get("samples") or not one.get("pointless_under"):
                return "the extension names %s, which has to be a component with that role and benchmark, with its samples and the size of model under which it is pointless" % name
    asked = {name for tier in definition["tiers"].values() for name in tier["panels"]} | set(definition["on_request"])
    for name, one in definition["on_request"].items():
        if "panel" in one and "panels" in one:
            return "%s runs on request with one panel or with a choice of several, not both" % name
    for name in sorted(asked | set(definition["run_order"])):
        if name not in components:
            return "%s is asked and is not a component" % name
    for name in components:
        if name not in asked or name not in definition["run_order"]:
            return "%s is in no tier and not on request, or has no place in the run order" % name
    for name, one in definition["on_request"].items():
        # An agent's benchmark names its tasks with its option, so it may be in a tier and also be asked for on other tasks. No other may.
        if not components.get(name, {}).get("agent") and any(name in tier["panels"] for tier in definition["tiers"].values()):
            return "%s is both in a tier and on request" % name
    needs = [name for name, one in components.items() if one.get("needs_customer")]
    customer = definition.get("customer") or {}
    if needs and not all(customer.get(key) for key in ("model", "context_tokens", "threads", "memory_gb", "why")):
        return "%s needs a customer model, and the definition has to name it with its context, threads, memory and the reason for it" % needs[0]
    for name, one in components.items():
        if ("floor_from_panel" in one or "floor_share_from_panel" in one) and one.get("floor_by_panel"):
            return "%s takes its floor from the panel and names floors by panel as well" % name
        if "floor_from_panel" in one and "floor_share_from_panel" in one:
            return "%s takes its floor from the panel in two ways" % name
        if one.get("model_code", IN_A_SANDBOX) != IN_A_SANDBOX:  # grading runs programs that the model wrote
            return "%s may run the model's programs in a sandbox and nowhere else: model_code can only be %s" % (name, IN_A_SANDBOX)
        if "counted_from_questions" in one and (one["role"] != "counted" or not one.get("shown_below_that_because")):
            return "%s counts from a number of questions on, so it has to be counted and say why it is only shown below that" % name
        if "reply_limit_escalates_to" in one and (one["reply_limit_escalates_to"] <= one["reply_limit_tokens"] or one.get("conversations") or one.get("agent") or one.get("clustered")):
            return "%s can escalate its reply limit only to a larger one, and only if one question is one reply" % name
    names = [one.get("name") for one in definition["tiers"].values()]
    if any(names) and (not all(isinstance(name, str) and re.fullmatch(r"[A-Za-z]+", name) for name in names) or len({name.casefold() for name in names}) != len(names)):
        return "either no tier has a name, or each has one of its own, of letters alone"
    for tier, spec in definition["tiers"].items():
        for name in spec.get("shown", ()):
            if name not in spec["panels"] or "counted_from_questions" not in components[name]:
                return "the tier %s shows %s without counting it, so it has to ask it, and %s has to say from how many questions on it counts" % (tier, name, name)
        if not any(components[name]["role"] == "counted" and name not in spec.get("shown", ()) for name in spec["panels"]):
            return "the tier %s asks no counted component, so it has no index" % tier
    for name, one in ((definition.get("batches") or {}).get("components") or {}).items():
        if name not in components or one.get("order") not in ORDERS or type(one.get("size")) is not int or one["size"] < 1 or type(one.get(larger_tier(definition))) is not int:
            return "the batches of %s need a component, a size, an order (%s) and the number of batches of the %s tier" % (name, ", ".join(ORDERS), larger_tier(definition))
        for tier, key in ((first_tier(definition), "first"), ("full", "whole")):
            asked_with = (definition["tiers"].get(tier) or {}).get("panels", {}).get(name)
            if asked_with not in (None, one.get(key)):
                return "the %s tier asks %s with %s, and its batches name %s as their %s panel" % (tier, name, asked_with, one.get(key), key)
    for tier, one in ((definition.get("reply_limits") or {}).get("by_tier") or {}).items():
        # A tier without a list doubles its limit each time, and can still say how many at once and where to sample.
        steps = one.get("limits", [1, 2]) if isinstance(one, dict) and one else None
        if tier not in definition["tiers"] or not isinstance(steps, list) or not steps or not all(type(step) is int for step in steps) or steps != sorted(set(steps)) \
                or type(one.get("one_limit_where_it_fits", False)) is not bool or set(one) - {"limits", "one_limit_where_it_fits", "most_at_once", "sampling_on_card"} \
                or one.get("sampling_on_card", WHERE_IT_WORKS) not in (WHERE_IT_WORKS, WHERE_PLAIN) \
                or type(one.get("most_at_once", 2)) is not int or not 2 <= one.get("most_at_once", 2) <= MAX_CONCURRENCY:
            return "the reply limits of the tier %s have to be a tier's, one or more, and rising; one_limit_where_it_fits is true or false, most_at_once 2 to %d, sampling_on_card %s or %s" % (
                tier, MAX_CONCURRENCY, WHERE_IT_WORKS, WHERE_PLAIN)
        if len(steps) == 1 and ("one_limit_where_it_fits" in one or any("reply_limit_escalates_to" in part for part in components.values()) or not any(
                part["reply_limit_tokens"] == steps[0] for part in components.values())):
            return "the reply limits of the tier %s are one alone, with which it asks once: so no benchmark can go on to a larger one, and the benchmarks have to name it" % tier
    for one in (definition.get("extras") or {}).get("choose", ()):
        if one.get("component") not in definition["on_request"] or not one.get("answers") or not one.get("seen"):
            return "the extra %s has to run on request, and to say what it answers and how long it was seen to take" % one.get("component")
    if "reasoning" in definition and (definition["reasoning"].get("asked_at") != "highest" or not all(definition["reasoning"].get(key) for key in ("what", "set_by", "off", "cut_off"))):
        return "reasoning says that a model is asked at its highest level, what that is, how it is set, what thinking off is and what becomes of replies that are cut off"
    if WITHOUT_A_MAKER in definition:
        said, before = definition[WITHOUT_A_MAKER], definition.get("based_on") or {}
        if said.get("rule") != "v1" or {step: (one.get("outcome"), one.get("mark")) for step, one in (said.get("steps") or {}).items()} != _STEPS or not all(
                said.get(key) for key in ("what", "sent", "recorded", "never_a_reference")) or not before.get("index") or not re.fullmatch(r"[0-9a-f]{64}", str(before.get("sha256"))):
            return "%s is for the steps S3 and S4 of settings rule v1, each with its name and its mark, and based_on has to name the definition that it is beside, with its digest" % WITHOUT_A_MAKER
    flags = [one.get("flag") for one in definition["on_request"].values()]
    for name, one in definition["on_request"].items():
        shape = r"--[a-z]+(-[a-z]+)*" if "panel" in one else r"--[a-z]+(-[a-z]+)* [A-Z]+" if "panels" in one else None  # a switch, or an option that takes the choice
        if shape and not re.fullmatch(shape, str(one.get("flag"))) or flags.count(one.get("flag")) != 1:
            return "%s runs on request, and needs a flag of its own such as --tool-use-diagnostic" % name
    count = definition.get("citation_count")
    if count is not None:
        for name in count["cited_by"]:
            if name not in components:
                return "citation_count names %s, which is not a component" % name
        for name, one in components.items():
            said = [cited_line(count, name)] if name in count["cited_by"] else []
            if one.get("cited_in_2026_cards") != said:
                return "%s does not say what citation_count says about it: %s" % (name, said[0] if said else "nothing")
    for one in definition["categories"]:
        counted = [name for name, spec in components.items() if spec["category"] == one["id"] and spec["role"] == "counted"]
        if bool(counted) == bool(one.get("no_counted_component")):
            return "the category %s needs a counted component, or the reason why it has none" % one["id"]
    return ""


def first_tier(definition: Mapping[str, Any]) -> str:
    """The tier whose panels are batch 1 of each benchmark. Up to candidate.16 it is the quick tier, and no file says so."""
    return (definition.get("batches") or {}).get("first_tier", "quick")


def state_words(definition: Mapping[str, Any]) -> str:
    """What a report says the index is, from the definition's own `state`: "experimental candidate", "experimental draft". Every index is
    experimental today, and of a released one there is no more to say."""
    return "experimental" if definition["state"] == RELEASED else "experimental %s" % definition["state"]


def index_words(definition: Mapping[str, Any]) -> str:
    """How the first line of a report names the index: "capability index v0.2", or "capability index" where the definition has no name for people."""
    named = definition.get("name") or "Capability index"
    return named[0].lower() + named[1:]


def tier_name(definition: Mapping[str, Any], tier: str) -> str:
    """What a person reads for a tier, and types: its name, or its id in a definition that gives its tiers no names."""
    return (definition["tiers"].get(tier) or {}).get("name") or tier


def without_a_maker(definition: Mapping[str, Any]) -> bool:
    """Whether this index is the one for model files where InferGrade could not establish the maker's settings. A run of it is no measurement of any other index, and never a reference."""
    return WITHOUT_A_MAKER in definition


def _beside() -> Tuple[str, ...]:
    return (V021,) if CURRENT == V02 else ()


def offered() -> Tuple[str, ...]:
    """The indexes that `--index` takes: the current one and the one beside it, the drafts, and the last candidate, also once it is no longer the current one.
    The one beside it is there for its job's run and to read one: a person who asks it by hand is told why not."""
    return tuple(dict.fromkeys((CURRENT, *_beside(), *DRAFTS, LAST_CANDIDATE)))


def frozen() -> Tuple[str, ...]:
    """The released indexes, which a worker offers to the Hub: their files never change. The one beside the current is offered only by a worker that fetches what a job names
    (`capability_index_job.runnable`). A draft is offered only where it was named, and a candidate never. A person can still ask one by hand, see `offered`."""
    return (CURRENT, *_beside())


def questions(definition: Mapping[str, Any], tier: str) -> int:
    """How many questions the tier asks of the benchmarks that it counts. A tier's name does not say it, and this does."""
    from . import public_harness as lane  # here, because that module is large and only this needs it
    return sum(len(lane.load_panel(panel)["item_ids"]) for name, panel in definition["tiers"][tier]["panels"].items() if definition["components"][name]["role"] == "counted")


def ambiguous(definition: Mapping[str, Any], word: str) -> Optional[str]:
    """Why this word for a tier has to be refused where the line names no index, or None.

    A script that says `--tier standard` was written when another index was the default. Where the index that this one goes on from has a
    tier of that word with other questions, the script would run another workload than it did and nobody would see it."""
    before = definition.get("succeeds")
    if not before or not (FOLDER / (before + ".json")).is_file():
        return None
    old, said = load(before), word.casefold()
    if said not in old["tiers"]:
        return None
    try:
        now = tier_by_id(definition, said)[0]
    except DefinitionError:  # no tier here has that id, or it is another's name: it is refused as such
        return None
    meant = same_tier(old, said, definition)
    if meant == now:
        return None
    ways = ["leave --tier out for the %d" % questions(definition, now)] if now == first_tier(definition) else []
    ways += ["%s for what asks the %d" % (" ".join(tier_arguments(definition, meant)), questions(old, said))] if meant else []
    return "%s asks %d questions in %s, and asked %d in %s, which was the default before. Say which: %s, or name the index with --index" % (
        word, questions(definition, now), definition["index"], questions(old, said), before, " or ".join(ways))


def tier_arguments(definition: Mapping[str, Any], tier: str) -> List[str]:
    """The words of a command line that select this tier of this index and can mean no other: its name where tiers have names, else its id.
    Whatever turns a stored id into a command goes through here."""
    return ["--tier-name", tier_name(definition, tier).lower()] if definition["tiers"][tier].get("name") else ["--tier", tier]


def tier_by_name(definition: Mapping[str, Any], word: str) -> str:
    """--tier-name: the id of the tier that a person reads under this name, in any case."""
    names = {one["name"].casefold(): tier for tier, one in definition["tiers"].items() if one.get("name")}
    if not names:
        raise DefinitionError("%s gives its tiers no names. Say --tier with one of: %s" % (definition["index"], ", ".join(definition["tiers"])))
    if word.casefold() not in names:
        raise DefinitionError("%s has no tier shown as %s. It has: %s" % (definition["index"], word, ", ".join(tier_name(definition, tier) for tier in definition["tiers"])))
    return names[word.casefold()]


def tier_by_id(definition: Mapping[str, Any], word: str) -> Tuple[str, Optional[str]]:
    """--tier: the tier with this stored id, and a line that says what it is shown as, or None.

    An id that is also the name of another tier is refused, with what each of the two asks: a person who types it may mean the one, and a
    script that hands a stored id back the other. Which words those are follows from the definition. A name is no id and is refused too."""
    named = {one["name"].casefold(): tier for tier, one in definition["tiers"].items() if one.get("name")}.get(word.casefold())
    stored = {tier.casefold(): tier for tier in definition["tiers"]}.get(word.casefold())
    if named and stored and named != stored:
        raise DefinitionError("%s says two tiers of %s: the one shown as %s asks %d questions that count, and the one stored as %s, shown as %s, asks %d. Write %s or %s" % (
            word, definition["index"], tier_name(definition, named), questions(definition, named), stored, tier_name(definition, stored), questions(definition, stored),
            *(" ".join(tier_arguments(definition, tier)) for tier in (named, stored))))
    if word in definition["tiers"]:
        return word, "%s is the tier shown as %s." % (word, tier_name(definition, word)) if tier_name(definition, word) != word else None
    if named:
        raise DefinitionError("--tier takes a stored id, and %s is what a tier of %s is shown as. Write %s" % (word, definition["index"], " ".join(tier_arguments(definition, named))))
    raise DefinitionError("%s has no tier %s. It has: %s" % (definition["index"], word, ", ".join(
        "%s (%s)" % (tier, " ".join(tier_arguments(definition, tier))) if definition["tiers"][tier].get("name") else tier for tier in definition["tiers"])))


def larger_tier(definition: Mapping[str, Any]) -> str:
    """The tier of which `batches` says how many batches it asks of each benchmark."""
    return (definition.get("batches") or {}).get("larger_tier", "standard")


def same_tier(asked: Mapping[str, Any], tier: str, here: Mapping[str, Any]) -> Optional[str]:
    """The tier of the definition `here` that asks what `tier` of the definition `asked` does, whatever the two are called.

    Found by the panels, not by a list of names: every benchmark that the tier here counts was asked with the same panel there. Where
    several fit, the one with the most benchmarks. None where none fits: candidate.16's full tier has no counterpart in v0.1. Two
    definitions with the same names of tiers mean the same tiers by them."""
    if list(asked["tiers"]) == list(here["tiers"]):
        return tier if tier in here["tiers"] else None
    theirs, fitting = (asked["tiers"].get(tier) or {}).get("panels", {}), []
    for name, one in here["tiers"].items():
        counted = {part: panel for part, panel in one["panels"].items() if here["components"][part]["role"] == "counted"}
        if all(theirs.get(part) == panel for part, panel in counted.items()):
            fitting.append((len(counted), name))
    return max(fitting)[1] if fitting else None


def cited_line(count: Mapping[str, Any], name: str) -> str:
    """One benchmark's line of the count of model cards, as a component carries it. A count by size of model has its total under `all`."""
    cited = count["cited_by"][name]
    return "%s: %d of %d %s" % (count["counted_on"], cited["all"] if isinstance(cited, dict) else cited, count["releases"], count["of"])


def tables(definition: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, str]], Dict[str, str],
                                                    Tuple[str, ...], Dict[str, str], Dict[str, List[str]]]:
    """Components, the panels of each tier, the fixed panel of what runs only on request, the run order, the categories'
    names, and for a category without a counted component the reason."""
    components: Dict[str, Dict[str, Any]] = {}
    earlier = {key: words for key, words in _BEFORE.items() if not any(key in one for one in definition["components"].values())}
    for name, one in definition["components"].items():
        spec = {_NAMES.get(key, key): value for key, value in one.items() if key != "role"}
        spec.update({key: words[name] for key, words in earlier.items() if name in words})
        if one["role"] == "diagnostic":
            spec["diagnostic"] = True
        if one["role"] == EXTENSION:  # never part of the index, as a diagnostic is not, and reported in a place of its own
            spec["diagnostic"] = spec["extension"] = True
        if "floor_strata" in spec:
            spec["floor_strata"] = tuple(spec["floor_strata"])
        components[name] = spec
    return (components, {name: dict(tier["panels"]) for name, tier in definition["tiers"].items()},
            {name: one["panel"] for name, one in definition["on_request"].items() if "panel" in one}, tuple(definition["run_order"]),
            {one["id"]: one["name"] for one in definition["categories"]},
            {one["id"]: [one["no_counted_component"]] for one in definition["categories"] if one.get("no_counted_component")})


def described(definition: Mapping[str, Any]) -> str:
    """The index as a tree: categories, their components, and the panel each tier asks."""
    lines = ["%s%s (%s)" % (definition["name"] + ", " if definition.get("name") else "", definition["index"], definition["state"]), "  " + definition["what_it_answers"], "  " + definition["aggregation"], ""]
    for category in definition["categories"]:
        lines.append("%s: %s" % (category["name"], category["question"]))
        for name, one in definition["components"].items():
            if one["category"] != category["id"] or one["role"] == EXTENSION:
                continue
            where = ", ".join("%s %s" % (tier_name(definition, tier), spec["panels"][name]) for tier, spec in definition["tiers"].items() if name in spec["panels"]) \
                or "on request, %s%s" % (definition["on_request"][name]["flag"], " (%s)" % ", ".join(definition["on_request"][name]["panels"]) if "panels" in definition["on_request"][name] else "")
            lines.append("  %-18s %s%s" % (one["name"], one["role"], ": " + one["why_diagnostic"] if one["role"] == "diagnostic" else ""))
            lines.append("  %-18s %s" % ("", one["measures"]))
            lines.append("  %-18s %s" % ("", where))
            if "citation_count" in definition and one.get("cited_in_2026_cards"):
                lines.append("  %-18s cited in model cards, %s" % ("", one["cited_in_2026_cards"][0]))
        if category.get("no_counted_component"):
            lines.append("  no counted component: %s" % category["no_counted_component"])
        lines.append("")
    for tier, spec in definition["tiers"].items():
        lines.append("Tier %s%s: %s" % (tier_name(definition, tier), " (stored as %s)" % tier if spec.get("name") else "", spec["for"]))
        left = left_out_by(definition, tier)
        if left:
            lines.append("  counted and not asked in this tier: %s" % ", ".join(definition["components"][name]["name"] for name in left))
        for name in spec.get("shown", ()):
            lines.append("  asked and shown, not counted in this tier: %s, which counts from %d %s on" % (
                definition["components"][name]["name"], definition["components"][name]["counted_from_questions"], "conversations" if definition["components"][name].get("conversations") else "questions"))
    lines.append("")
    extras = definition.get("extras")
    if extras:
        lines += ["Extras: " + extras["what"]]
        for one in extras["choose"]:
            sizes = list(definition["on_request"][one["component"]].get("panels") or (definition.get("extension") or {}).get("components", {}).get(one["component"], {}).get("samples") or ())
            lines += ["  %-18s %s%s" % (one["component"], one["answers"], " Sizes: %s." % ", ".join(sizes) if sizes else ""),
                      "  %-18s seen to take: %s%s" % ("", one["seen"].rstrip("."), ". Needs %s" % one["needs"] if one.get("needs") else "")]
        lines.append("")
    extension = definition.get("extension")
    if extension:
        lines += ["%s: %s" % (extension["name"], extension["question"]), "  " + extension["what"], "  " + extension["asked"], "  " + extension["needs"], "  " + extension["look_first"]]
        for name, one in extension["components"].items():
            lines.append("  %-18s %s, on %s. Pointless under %s: %s" % (definition["components"][name]["name"], one["benchmark"], " or ".join(one["samples"]), one["pointless_under"], one["why"]))
            if one.get("not_comparable"):
                lines.append("  %-18s %s" % ("", one["not_comparable"]))
        lines.append("")
    batches = definition.get("batches")
    if batches:
        lines += ["Batches: " + batches["what"], "  " + batches["tiers"], "  " + batches["next"], "  " + batches["pooled"], "  " + batches["limit"]]
        lines += ["  %-18s batches of %d, %s" % (definition["components"][name]["name"], one["size"], "the %s tier asks %d of them" % (tier_name(definition, larger_tier(definition)), one[larger_tier(definition)])
                                                       if one[larger_tier(definition)] else "asked by no tier")
                  for name, one in batches["components"].items()] + [""]
    limits = definition.get("reply_limits")
    if limits:
        rising = ["%s %s to %s" % (one["name"], format(one["reply_limit_tokens"], ","), format(one["reply_limit_escalates_to"], ","))
                  for one in definition["components"].values() if "reply_limit_escalates_to" in one]
        lines += ["Reply limits: " + limits["escalating"], "  " + limits["why"], "  Escalating: %s" % "; ".join(rising)] if "escalating" in limits else [
            "Reply limits: " + limits["asked_once"], "  " + limits["why"], "  " + limits["why_one_limit"]]
        for tier in definition["tiers"]:
            one = (limits.get("by_tier") or {}).get(tier) or {}
            if limits.get("by_tier"):
                lines.append("  %-9s %s" % (tier_name(definition, tier), (", ".join(format(step, ",") for step in one["limits"]) if one.get("limits") else "every doubling up to the benchmark's last limit") + (
                    "; one asking with the last where the cards, or a Mac's memory, hold it" if one.get("one_limit_where_it_fits") else "") + (
                    "; at most %d at once, as many as the free memory of the cards or of a Mac holds" % one["most_at_once"] if one.get("most_at_once") else "") + (
                    "" if not one.get("sampling_on_card") else "; sampling on the card where that works" + (
                        ", for a model whose sampler has no top-k and no penalty" if one["sampling_on_card"] == WHERE_PLAIN else ""))))
        lines.append("")
    if definition.get("reasoning"):
        lines += ["Reasoning: " + definition["reasoning"]["what"], *("  " + definition["reasoning"][key] for key in ("set_by", "off", "cut_off")), ""]
    if without_a_maker(definition):
        said = definition[WITHOUT_A_MAKER]
        lines += ["Settings: " + said["what"], *("  %s: %s" % (step, one["what"]) for step, one in said["steps"].items()), *("  " + said[key] for key in ("sent", "recorded", "never_a_reference")), ""]
    customer = definition.get("customer")
    if customer:
        needs = ", ".join(one["name"] for one in definition["components"].values() if one.get("needs_customer"))
        lines += ["The customer of %s: %s, on the processor with %d threads, a context of %s tokens, about %d GB of memory." % (
            needs, customer["model"], customer["threads"], format(customer["context_tokens"], ","), customer["memory_gb"]), "  " + customer["why"], ""]
    lines += ["A benchmark is taken in when:"] + ["  - " + rule for rule in definition["admission"]] + ["", "It is retired: " + definition["retirement"]]
    if definition.get("known_limits"):
        lines += ["", "Known limits:"] + ["  - " + limit for limit in definition["known_limits"]]
    return "\n".join(lines)


def ladder(definition: Mapping[str, Any], name: str, tier: str) -> List[int]:
    """The reply limits that a tier asks one benchmark with, in order. One limit where the benchmark's limit does not escalate.

    A tier that names its limits (`reply_limits.by_tier`) asks with those between the benchmark's first limit and its last;
    a tier that names none, and every definition before candidate.7, multiplies the first by the factor up to the last."""
    one, rule = definition["components"][name], definition.get("reply_limits") or {}
    first, last = one["reply_limit_tokens"], one.get("reply_limit_escalates_to")
    if not last:
        return [first]
    named = ((rule.get("by_tier") or {}).get(tier) or {}).get("limits")
    if named:
        return [first] + [step for step in named if first < step <= last]
    steps = [first]
    while steps[-1] * rule.get("factor", 2) < last:
        steps.append(steps[-1] * rule.get("factor", 2))
    return steps + [last]


def one_limit(definition: Mapping[str, Any], tier: str) -> bool:
    """Whether a run of this tier may ask every question once with its last limit, where the machine holds that."""
    return bool((((definition.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("one_limit_where_it_fits"))


def asks_once(definition: Mapping[str, Any], tier: Optional[str]) -> bool:
    """Whether this tier names one reply limit alone. Then every question is asked once on every machine, and how many are asked at once, and
    whether benchmarks share one queue, decide only when each is asked."""
    return len((((definition.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("limits") or ()) == 1


def most_at_once(definition: Mapping[str, Any], tier: str) -> Optional[int]:
    """The most questions at once where the cards' memory decides how many. None where the tier leaves that to a fixed number."""
    return (((definition.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("most_at_once")


def samples_on_card(definition: Mapping[str, Any], tier: str, sent: Mapping[str, Any]) -> Tuple[bool, str]:
    """(whether a run of this tier asks its server to sample on the graphics card where that works, why), for a model with these sampler settings as sent."""
    rule = (((definition.get("reply_limits") or {}).get("by_tier") or {}).get(tier) or {}).get("sampling_on_card")
    if not rule:
        return False, "the_tier_does_not_ask_for_it"
    if rule == WHERE_PLAIN and not card_sampling.plain_sampler(sent):
        return False, card_sampling.SAMPLER
    return True, "the_tier_asks_where_the_sampler_is_plain" if rule == WHERE_PLAIN else "the_tier_asks_where_it_works"


def left_out_by(definition: Mapping[str, Any], tier: str) -> List[str]:
    """The counted components that another tier asks and this one does not. With any, the tier's index is an estimate."""
    panels = (definition["tiers"].get(tier) or {}).get("panels", {})
    return [name for name, one in definition["components"].items() if one["role"] == "counted" and name not in panels
            and any(name in other["panels"] for other in definition["tiers"].values())]


def shown_by(definition: Mapping[str, Any], tier: str) -> List[str]:
    """The counted components that this tier asks and only shows, because it asks fewer questions of them than they count from.
    The tier's index is an estimate without them, as without one that it does not ask."""
    return list((definition["tiers"].get(tier) or {}).get("shown", ()))
