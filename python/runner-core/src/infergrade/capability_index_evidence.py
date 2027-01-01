"""What a report of the capability index shows of how its run was asked, and how long one task took.

A result is public, and a run counts as asked at the definition's own settings only where its report shows that. So a report says these things for
every run, also where they are the usual ones, and says nothing where the run's own files do not show it. A gap is never filled with a default.

- **On each row, `server`**: the context that one place had, the types of the KV cache, the build, where and how it sampled and whether it showed the level of
  reasoning, as the model's server itself reported them while it was asked. **`harness`**: the pinned packages that asked and graded, with their versions and the digest of the lock file.
- **In the setup** the same for the whole run (`context_tokens`, `kv_cache`, `server_build`, `sampling`, `reasoning_confirmed`, `harnesses`), and **`overrides`**: what a person or a job
  set otherwise than the definition, and that can change an answer, a grade or what is asked.
- **`time_per_task`**: how long one question took, from being sent until its reply had ended.

Reads the files of a run. Starts nothing, writes nothing, and asks no model.
"""
from __future__ import annotations

from collections import Counter
import contextlib
import json
import math
from pathlib import Path
import re
import statistics
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from infergrade import capability_index_batches as batches
from infergrade import capability_index_file_settings as file_settings
from infergrade import llama_cpp_builds
from infergrade import llama_cpp_sampler_defaults
from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_escalate as escalate
from infergrade import public_harness_kv_cache as kv_cache
from infergrade import public_harness_queue as queue

HOURS = 12.0  # the most hours for one benchmark that a run has without --hours
NOTHING = "nothing that can change an answer, a grade or what is asked"
MOST_LOAD_BYTES = 64 * 2**20  # a server says that its model is loaded long before that
# Of 30 questions the slowest tenth is three, of 50 five. A 95th percentile would rest on one or two of them, and one odd question would be the figure.
SLOW = 0.9
NOT_SHOWN = "not_shown_by_the_server"
TEMPLATE = "template"  # in the proof of a run at the template's own default: what the template was seen to do
MARKER, FIXED, AS_EXPECTED = "declared_marker", "fixed_mode", "the_prompt_is_the_one_of_its_fixed_mode"
DOOR, HARNESS, AGENT = "the_queues_door", "the_benchmark_tool", "the_agents_own_time"  # whose clock a time is by
_TAG = re.compile(r"-(b\d+)-")


# The server ------------------------------------------------------------------------------------------------

def _load_lines(log: Path, start: int) -> bytes:
    """What a server wrote from here on until its model was loaded. The rest of a log can be long and is not read."""
    held = b""
    with log.open("rb") as handle:
        handle.seek(start)
        while len(held) < MOST_LOAD_BYTES:
            more = handle.read(2**20)
            held += more
            if not more or len(kv_cache.load_part(held)) < len(held):
                break
    return kv_cache.load_part(held)


def _asked_at(folder: Path, report: Mapping[str, Any]) -> List[Tuple[Mapping[str, Any], Path, int, Optional[Mapping[str, Any]]]]:
    """(what the server reported of itself, its log, where in it this start begins, what is known of the prompts of all questions up to its end) for each start
    of a server that was asked questions."""
    records = sorted((folder / escalate.RUNGS).glob("*/run.json")) or [folder / "run.json"]
    found = []
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(record.get("attempts"), list):
            found += [(one.get("server") or {}, path.parent / "private/server.log", one.get("server_log_start"), one.get(lane.PROMPTS)) for one in record["attempts"] if one.get("asked")]
        else:  # the agent-tasks lane keeps one record of its server
            found.append((report.get("reported_server") or {}, path.parent / "private/server.log", 0, None))
    return found


Proof = Tuple[Optional[bool], Optional[str], Optional[str], str]  # confirmed, kind, against, because


def _together(told: Sequence[Proof]) -> Proof:
    """What several proofs show together, whatever their order: a kind only where every one of them has it. Otherwise what is said against it, and before that
    what is missing: a contradiction before a gap, and among those the first by their words."""
    if not told:
        return None, None, None, NOT_SHOWN
    against = sorted((one for one in told if one[1] is None), key=lambda one: (one[0] is not False, one[3]))
    if against:
        return against[0]
    kinds = sorted(set(told), key=repr)
    return kinds[0] if len({one[1] for one in kinds}) == 1 else (None, None, None, "two_kinds_of_proof")


def _confirmed(starts: Sequence[Mapping[str, Any]], level: Optional[str], prompts: Optional[Mapping[str, int]] = None, answered: Optional[int] = None, levels: Sequence[str] = ()) -> Dict[str, Any]:
    """Whether the server showed the way that this benchmark was asked to think, and by which `kind` of proof. Only prompts that it rendered count.

    - `two_documented_levels`: the requested level renders another prompt than another documented one (`against`).
    - `on_against_off`: a model with a switch and no levels renders two prompts. For thinking off, no level (`levels` are the documented ones) may render its prompt either.
    - `declared_marker`: with one documented level, the words that the model's entry declares of its pinned template are in the prompt.
    - `fixed_mode`: nothing can be selected, and the prompt is the one that the entry declares. It is no level that was selected, so `confirmed` stays null.

    A kind stands only where every start of the server that was asked shows it. For each kind a request as the harness sends it has to render the selected prompt. Where the benchmark's saved answers hold each whole question, `answered` is
    their number, also of a benchmark that did not finish or was continued, and each of those questions has to have reached the model as long as the server renders it
    so (`prompts`). For a switch, at least one has to be of another length the other way. `answered` is None for a conversation, which has no such count. `confirmed` is false where something shows the contrary, and null where nothing shows it."""
    def one_start(one: Mapping[str, Any]) -> Proof:
        if level == batches.TEMPLATES_OWN and one.get("thinking_switch") is not True:  # nothing contradicts it: there may be no switch
            return None, None, None, "its_levels_are_not_declared"
        if level in (batches.NO_THINKING, batches.ALWAYS):
            shown = one.get(lane.FIXED_SHOWN)
            if shown is not True:
                return (False, None, None, "another_prompt_than_the_fixed_mode_has") if shown is False else (None, None, None, NOT_SHOWN if lane.FIXED_SHOWN in one else "no_fixed_mode_is_declared")
            said: Proof = (None, FIXED, None, AS_EXPECTED)
        elif level in (batches.ON, batches.OFF, batches.TEMPLATES_OWN):
            differ = one.get("thinking_switch")
            if differ is not True:
                return (False, None, None, "on_and_off_render_alike") if differ is False else (None, None, None, NOT_SHOWN)
            apart = one.get(lane.OFF_PROOF)
            if level == batches.OFF and (apart or levels) and (apart or {}).get("apart") is not True:  # a prompt that is a level's is no off, whatever on renders
                return (apart["apart"], None, None, apart["because"]) if apart else (None, None, None, "off_was_not_held_against_the_levels")
            said = (True, "on_against_off", batches.ON if level == batches.OFF else batches.OFF, "on_and_off_render_differently")
        else:  # a report from before the proof was recorded has the old word alone, which rested on refusals too
            proof = one.get(lane.EFFORT_PROOF) or {"against": None, "because": NOT_SHOWN}
            if one.get(lane.EFFORT_CONFIRMED) is not True or not one.get(lane.EFFORT_PROOF):
                return (one.get(lane.EFFORT_CONFIRMED) if one.get(lane.EFFORT_PROOF) else None), None, None, proof["because"]
            said = (True, "two_documented_levels" if proof["against"] else MARKER, proof["against"], proof["because"])
        matches = one.get(lane.PRODUCTION)
        return said if matches is True else (False, None, None, "the_benchmarks_requests_render_another_prompt") if matches is False else (None, None, None, "the_benchmarks_requests_were_not_rendered")

    found = _together([one_start(one) for one in starts])
    if found[1] and answered is not None:
        if not prompts or prompts["questions"] != answered:
            found = (None, None, None, "not_every_saved_answer_was_checked")
        elif prompts["as_rendered"] != answered:
            found = (False, None, None, "a_question_reached_the_model_as_another_prompt")
        elif found[1] == "on_against_off" and not prompts["told_apart"]:
            found = (None, None, None, "no_question_tells_on_from_off")
    return {**dict(zip(("confirmed", "kind", "against", "because"), found)), "prompts": dict(prompts) if prompts else None, **(
        {TEMPLATE: _same([_template(one) for one in starts])} if level == batches.TEMPLATES_OWN else {})}


def _template(one: Mapping[str, Any]) -> Dict[str, Any]:
    """What one start of the server showed of a chat template whose levels nobody declared: whether on and off are two prompts, and `lane._level_names`."""
    return {"on_and_off_differ": one.get("thinking_switch"), **(one.get(lane.NAMES) or {"unknown_name": None, "rendered_like": [], "names": []})}


def _same(found: Sequence[Any]) -> Any:
    """What all of them are. None where two differ or there is none."""
    return found[0] if found and all(one == found[0] for one in found) else None


def _sampled(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Where the model's server sampled, with which chain and settings, by what it logged for its replies. `servers` has it for every start that was asked, in
    order, each as it is. Beside it the same over all of them: `settings` is null where two differ."""
    servers = []
    for one in report.get("attempts") if isinstance(report.get("attempts"), list) else []:
        if one.get("asked"):
            logged = one.get("server_logged") or {}
            chains = list(logged.get("sampler_chains") or [])
            servers.append({"attempt": one.get("number"), "replies": logged.get("generations"), "ran_on": _place(chains), "chains": chains, "settings": list(logged.get("samplers") or [])})
    chains, settings = sorted({chain for one in servers for chain in one["chains"]}), [values for one in servers for values in one["settings"]]
    return {"ran_on": _place(chains), "chains": chains, "settings": settings[0] if settings and all(one == settings[0] for one in settings) else None, "servers": servers}


def _place(chains: Sequence[str]) -> Optional[str]:
    marked = {name.startswith("+") for chain in chains for name in chain.split(" -> ")[1:] if not name.startswith("?")}  # "+" ran on the card, "?" does nothing
    return None if not marked else card_sampling.BOTH if len(marked) == 2 else card_sampling.CARD if marked == {True} else card_sampling.PROCESSOR


def server_of(folder: Path, report: Mapping[str, Any], level: Optional[str] = None, levels: Sequence[str] = ()) -> Dict[str, Any]:
    """What the server that asked this benchmark reported of itself: `context_tokens`, `kv_cache`, `build`, `sampling` and whether it showed the `level` of
    reasoning, each null where its files do not show it or show two. `server_sha256` and `beside_binary_sha256` are the digests by which the lane holds every start
    of a benchmark's server to the same program and libraries."""
    identity = report.get("identity") or {}
    asked = identity.get("server") or (identity.get("request") or {}).get("server") or {}  # as the lane names them: of llama-server itself, which only loads its libraries, and of what lies beside it
    found: Dict[str, Any] = {"context_tokens": None, "kv_cache": None, "build": None, "server_sha256": asked.get("binary_sha256"),
                             "beside_binary_sha256": asked.get("beside_binary_sha256") or identity.get("beside_binary_sha256"),
                             "sampling": _sampled(report), "reasoning": _confirmed([], level) if level else None}
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        starts = _asked_at(folder, report)
        contexts, builds = [one.get("context_tokens_per_slot") for one, *_ in starts], {one.get("build") for one, *_ in starts}
        if contexts and all(type(one) is int and one > 0 for one in contexts) and (len(set(contexts)) == 1 or (folder / escalate.RUNGS).is_dir()):
            found["context_tokens"] = max(contexts)  # where a larger reply limit was asked after a smaller one: the last one's
        found["build"] = builds.pop() if len(builds) == 1 else None
        panel = lane.load_panel(identity["panel_id"]) if identity.get("panel_id") else None
        found["reasoning"] = _confirmed([one for one, _, _, _ in starts], level, next((one[3] for one in reversed(starts) if one[3]), None),
                                          sum("output_tokens" in item for item in report["items"]) if panel and lane.prompts_are_checked(panel) else None, levels) if level else None
        types = []
        for _, log, start, _ in starts:
            seen = kv_cache.read(_load_lines(log, start))
            types.append((seen["k"], seen["v"]))
        if types and len(set(types)) == 1 and None not in types[0]:
            found["kv_cache"] = dict(zip("kv", types[0]))
    return found


def with_cache(folder: Path, setup: Mapping[str, Any]) -> Dict[str, Any]:
    """A run folder's own setup with the types of each benchmark's KV cache, by its server's log: `kv_cache_by_benchmark`, as its report has it."""
    found = {}
    for saved in sorted(folder.glob("runs/*/report.json")):
        with contextlib.suppress(OSError, ValueError):
            found[saved.parent.name] = server_of(saved.parent, json.loads(saved.read_text(encoding="utf-8")))["kv_cache"]
    return {**setup, "kv_cache_by_benchmark": found}


def harness_of(identity: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The pinned packages that asked and graded this benchmark, as the lane checked them before it began."""
    held = identity.get("harness") or {}
    if not held.get("name") or not held.get("lock_sha256"):
        return None
    return {"name": held["name"], "lock_sha256": held["lock_sha256"], "packages": [{"name": one.get("name"), "version": one.get("version")} for one in held.get("packages") or []]}


def _whole(rows: Sequence[Mapping[str, Any]], pinned: Optional[bool]) -> Dict[str, Any]:
    """For the run: a kind of proof only where every benchmark that was asked has it (`_together`). `prompts` is over all benchmarks whose questions could be
    checked. What an entry declares is of the build that Runner pins, and shows nothing on another."""
    checked = [one["prompts"] for one in rows if one["prompts"]]
    found = _together([(one["confirmed"], one["kind"], one["against"], one["because"]) for one in rows])
    if found[1] in (MARKER, FIXED) and pinned is not True:
        found = (None, None, None, "what_the_entry_declares_is_of_the_pinned_build")
    return {**dict(zip(("confirmed", "kind", "against", "because"), found)), "prompts": {name: sum(one[name] for one in checked) for name in checked[0]} if checked else None,
            **({TEMPLATE: _same([one.get(TEMPLATE) for one in rows])} if any(TEMPLATE in one for one in rows) else {})}


# The pinned builds by what ran, not by a name: llama-server can be the very same file in two builds, and what lies beside it differs. They stand in Runner's own
# table of builds, whose `beside_server_sha256` is what a report calls `beside_binary_sha256`.
IN_NO_TABLE = "in no table of pinned builds"


def _server_build(setup: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """`expected`, what this Runner pins, `ran`, what the two digests on every row say that it was, and `pinned`, whether that is the same."""
    held, one = setup.get("server_expected"), {name: rows[0][name] if rows and all(row[name] == rows[0][name] for row in rows) else None for name in ("server_sha256", "beside_binary_sha256", "build")}
    expected = held and {name: held.get(name) for name in ("runtime", "archive_sha256", "server_sha256", "beside_binary_sha256")}
    pair, builds = (one["server_sha256"], one["beside_binary_sha256"]), llama_cpp_builds.every_pair()
    if expected and not expected["server_sha256"]:  # no archive was unpacked for this run, because the server was given by hand: what is known of the pinned one
        expected.update(zip(("server_sha256", "beside_binary_sha256"), next((found for found, name in builds.items() if name == expected["runtime"]), (None, None))))
    elif expected:  # the pair in the archive that Runner checked against its pin and unpacked for this run
        builds[expected["server_sha256"], expected["beside_binary_sha256"]] = expected["runtime"]
    ran = builds.get(pair) if None not in pair else None  # type: ignore[arg-type]
    tag = _TAG.search(ran or "")
    said = [row["build"] for row in rows if row["build"]]
    return {"expected": expected, "ran": {"runtime": ran or (batches.CUSTOM_SERVER if setup.get("runtime") == batches.CUSTOM_SERVER else IN_NO_TABLE) if rows else None,
                                          "archive_sha256": setup.get("server_archive_sha256"), **one},
            "pinned": ran == expected["runtime"] and bool(tag) and all(str(build).split("-")[0] == tag.group(1) for build in said) if expected and rows else None}


def of_setup(setup: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The setup with what its rows show: only of benchmarks that were asked, and a figure for the whole run only where all of them show the same."""
    asked = [row for row in rows if row.get("server")]
    caches, build = [row["server"]["kv_cache"] for row in asked], _server_build(setup, [row["server"] for row in asked])
    return {**{name: value for name, value in setup.items() if name not in ("server_expected", "server_archive_sha256")},
            "context_tokens": {row["component"]: row["server"]["context_tokens"] for row in asked if row["server"]["context_tokens"]},
            "kv_cache": caches[0] if caches and None not in caches and all(one == caches[0] for one in caches) else None,
            "kv_cache_by_benchmark": {row["component"]: row["server"]["kv_cache"] for row in asked},
            "sampling": {row["component"]: row["server"]["sampling"] for row in asked},
            **({"reasoning_confirmed": _whole([row["server"]["reasoning"] for row in asked], build["pinned"])} if setup.get("reasoning") else {}),
            "server_build": build,
            "harnesses": {row["component"]: row["harness"] for row in rows if row.get("harness")}}


# What was set by hand -----------------------------------------------------------------------------------------

def off_sampler(model: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What changes with thinking off, by a model's entry. Nobody gives it by hand: it is the sampler that the maker names for answering that way. Empty where that is the same one."""
    held, without = model.get("sampler") or {}, (model.get("reasoning") or {}).get("off_settings")
    return [] if not without or without == held.get("settings") else [
        {"name": "sampler", "value": {"settings": dict(without), "source": model["reasoning"]["source"]}, "instead_of": {"settings": dict(held["settings"]), "source": held.get("source")}}]


def with_what_followed(setup: Mapping[str, Any], listed: Mapping[str, Any]) -> Mapping[str, Any]:
    """The setup with `follows` on its thinking override, for a run from before that was recorded. Only where Runner lists this very file (`listed`) and the run asked with
    exactly the sampler that its maker names for thinking off."""
    given, follows = setup.get("overrides") or [], off_sampler(listed)
    if not follows or (setup["model"].get("sampler") or {}).get("settings") != follows[0]["value"]["settings"]:
        return setup
    return {**setup, "overrides": [{**one, FOLLOWS: follows} if one["name"] == "thinking" and one["value"] == batches.OFF and FOLLOWS not in one else one for one in given]}


def overrides(setup: Mapping[str, Any], *, tier: Mapping[str, str], own_limits: Mapping[str, int], rises: Sequence[str], agents: Sequence[str], custom_server: bool, listed: Optional[Mapping[str, Any]],
              model: Mapping[str, Any], turns: Optional[int], python: Optional[str], earlier: Sequence[Mapping[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Every setting of this run that a person or a job gave otherwise than the definition, and that can change an answer, a grade or what is asked.

    Worked out from what the run does, not from the words of its command line: an option that repeats the definition's own value changes nothing. How
    many are asked at once, one queue, the seed and the machine change the speed or the draw. They are recorded in the setup and are not here.
    `listed`: Runner's own entry of this very model file. `earlier`: what an earlier call in the same folder recorded."""
    found: List[Dict[str, Any]] = []
    panels, left = setup["panels"], setup.get("left_out") or {}

    def given(name: str, value: Any) -> None:
        found.append({"name": name, "value": value})
    limits = {name: setup["reply_limits"][name] for name in panels if name in setup["reply_limits"] and (
        setup["reply_limits"][name] != own_limits[name] or name in rises and name not in (setup.get("reply_ceilings") or {}))}
    if limits:
        given("reply_limit", limits)
    thinking = setup.get("reasoning") or {}
    if thinking and thinking.get("asked") != "highest":
        given("thinking", thinking["asked"])
        if thinking["asked"] == batches.OFF and off_sampler(model):
            found[-1][FOLLOWS] = off_sampler(model)
    if thinking and model.get("reasoning") and model["reasoning"] != (listed or {}).get("reasoning"):
        given("thinking_levels", {"levels": list(model["reasoning"]["levels"]), "source": model["reasoning"]["source"]})
    if model["sampler"]["settings"] != ((listed or {}).get("sampler") or {}).get("settings"):
        given("sampler", {"settings": dict(model["sampler"]["settings"]), **({"defaults": dict(model["sampler"]["defaults"])} if llama_cpp_sampler_defaults.names_them(model["sampler"]) else {"source": model["sampler"].get("source")})})
    missing = [name for name in tier if name not in panels and name not in left]
    if missing:
        given("components", {"asked": [name for name in tier if name in panels], "not_asked": missing})
    beside = {name: panel for name, panel in panels.items() if name not in tier or not setup.get("batch") and panel != tier[name]}
    for name, members in (("extras", [one for one in beside if one not in agents]), ("extension", [one for one in beside if one in agents])):
        if members:
            given(name, {one: beside[one] for one in members})
    if int(setup["hours"] * 3600) != int(HOURS * 3600):
        given("hours", setup["hours"])
    if custom_server:
        given("server_binary", setup["server_sha256"])
    if turns:
        given("terminal_bench_turns", turns)
    if python:
        given("python", python)
    return found + [dict(one) for one in earlier if one["name"] == "python" and not python]


SAMPLER_IS: Dict[str, Tuple[Mapping[str, Any], str]] = {}  # by the digest of a listed file: its sampler's settings and what they are, where they are no recommendation of its maker


def sampler_is(model: Mapping[str, Any]) -> Optional[str]:
    """What the sampler of a run's model is, where it is not the one that the maker recommends. None where it is, or where another one was given by hand."""
    settings, words = SAMPLER_IS.get(str(model.get("sha256")), (None, None))
    return words if settings is not None and (model.get("sampler") or {}).get("settings") == settings else None


FOLLOWS = "follows"  # on an entry of `overrides`: what else changed with it, which nobody gave by hand
PYTHON_NOT_KNOWN = "not known"  # the `python` override's value where the Python that was given by hand did not say which one it is
_MAJOR_MINOR = re.compile(r"[0-9]{1,3}\.[0-9]{1,3}")


def python_said(printed: Optional[str]) -> str:
    """What the `python` override keeps of the Python that a person gave: its version as `3.12`, where its probe printed exactly that and nothing more.
    The probe's output is another program's: a wrapper can print a line of its own first, with a name or a folder of this machine in it. So anything
    else is not kept, and the override says that the version is not known."""
    return printed if isinstance(printed, str) and _MAJOR_MINOR.fullmatch(printed) else PYTHON_NOT_KNOWN


def thinking_words(level: str, follows: Sequence[Mapping[str, Any]] = ()) -> str:
    """How a run was asked to think, and the sampler that came with it where the maker names another one for that."""
    changed = next((one for one in follows if one["name"] == "sampler"), None)
    return batches.level_words(level) + ("" if not changed else ", and with it the maker's sampler for answering without thinking: %s; with thinking the maker gives %s" % (
        _settings(changed["value"]["settings"]), _settings(changed["instead_of"]["settings"])))


def sampler_that_followed(setup: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    """What changed with the way that this run was asked to think, by its overrides. Empty where nothing did."""
    return next((one[FOLLOWS] for one in setup.get("overrides") or [] if one["name"] == "thinking" and one.get(FOLLOWS)), ())


def way_words(setup: Mapping[str, Any]) -> str:
    """The same for the setup's line, by the setup's own record."""
    level, follows = batches.level_of(setup) if setup.get("reasoning") else batches.ON, sampler_that_followed(setup)
    return thinking_words(str(level), follows) if follows else "%s, %s" % (level_shown(setup), sampler_is(setup["model"]) or "the makers' sampler")


def sampler_apart(one: Mapping[str, Any], other: Mapping[str, Any]) -> Optional[Dict[str, List[Any]]]:
    """The sampler settings in which two setups differ, by name, each with both values. Empty where the sampler is the same, None where a setup does not say."""
    models = one.get("model") or {}, other.get("model") or {}
    key = "sampler_sent" if all(model.get("sampler_sent") for model in models) else "sampler"
    held = [(model.get(key) or {}) if key == "sampler_sent" else (model.get(key) or {}).get("settings") or {} for model in models]
    return {name: [side.get(name) for side in held] for name in dict.fromkeys([*held[0], *held[1]]) if held[0].get(name) != held[1].get(name)} if all(held) else None


def apart_in_words(found: Mapping[str, Sequence[Any]]) -> str:
    return ", ".join("%s (%s)" % (name.replace("_", " "), "; ".join("not named" if value is None else str(value) for value in values)) for name, values in found.items())


def _settings(value: Mapping[str, Any]) -> str:
    return ", ".join("%s %s" % (name.replace("_", " "), setting) for name, setting in value.items())


def override_words(one: Mapping[str, Any], name_of: Callable[[str], str], from_its_file: bool = False) -> str:
    """One entry of `overrides` for a reader, with every benchmark by its name. `from_its_file`: the run's setup says that its sampler is the one of the file's own header (`capability_index_file_settings`)."""
    name, value = one["name"], one["value"]
    return {"reply_limit": lambda: "reply limit of %s" % ", ".join("%s %s tokens" % (name_of(part), format(limit, ",")) for part, limit in value.items()),
            "thinking": lambda: thinking_words(value, one.get(FOLLOWS) or ()),
            "thinking_levels": lambda: "the model's levels of reasoning (%s)" % (", ".join(value["levels"]) or "none"),
            "sampler": lambda: "the sampler, %s (%s)" % ("the defaults of llama.cpp %s" % value["defaults"]["build"] if llama_cpp_sampler_defaults.names_them(value) else "quoted from the %s" % ("file's own header" if from_its_file else "model's card"), _settings(value["settings"])),
            "components": lambda: "%s not asked" % ", ".join(map(name_of, value["not_asked"])),
            "extras": lambda: "also asked: %s" % ", ".join(map(name_of, value)), "extension": lambda: "also asked: %s" % ", ".join(map(name_of, value)),
            "hours": lambda: "at most %g hours for a benchmark" % value, "server_binary": lambda: "a server of its own (sha256 %s...)" % value[:16],
            "terminal_bench_turns": lambda: "at most %d turns for a Terminal-Bench task" % value, "python": lambda: "the benchmark tools' Python (%s)" % value}.get(name, lambda: str(name).replace("_", " "))()


def by_hand_lines(found: Sequence[Mapping[str, Any]], name_of: Callable[[str], str], own_limits: Mapping[str, int]) -> List[str]:
    """For `plan` and the first lines of `run`: every entry of `overrides` in a line of its own, with what the index would do, and what that makes of the run."""
    def own(one: Mapping[str, Any]) -> str:
        limits = {part: own_limits[part] for part in one["value"]} if one["name"] == "reply_limit" else {}
        return {"reply_limit": "%s tokens" % format(next(iter(limits.values())), ",") if len(set(limits.values())) == 1 else ", ".join("%s %s tokens" % (name_of(part), format(limit, ",")) for part, limit in limits.items()),
                "thinking": "its highest level", "thinking_levels": "what Runner's own entry for this model file says, where there is one", "sampler": "what Runner's own entry for this model file says, where there is one",
                "components": "every benchmark of the tier", "extras": "the tier's benchmarks alone", "extension": "the tier's benchmarks alone", "hours": "%g hours" % HOURS,
                "server_binary": "the build that Runner pins", "terminal_bench_turns": "the benchmark's own limit", "python": "a Python that Runner finds"}.get(one["name"], "another")
    lines = ["By hand: %s; the index's own is %s." % (override_words(one, name_of), own(one)) for one in found]
    return lines and [*lines[:-1], "%s This run will count as other settings, not as a reference run." % lines[-1]]


def _cache_words(one: Optional[Mapping[str, str]]) -> str:
    return "keys %s, values %s" % (one["k"], one["v"]) if one else "types not shown by its server's log"


def _apart_words(held: Mapping[str, Any], prompts: Mapping[str, Any]) -> str:
    """What `told_apart` counts: the questions whose prompt would have another number of tokens the other way. The check compares numbers of tokens, so 0 is no finding against the level."""
    if held["kind"] == MARKER or not held["against"]:
        return ""
    other = "with thinking %s" % held["against"] if held["against"] in (batches.ON, batches.OFF) else "at %s effort" % held["against"]
    return ", by the number of tokens. %s" % ("That number is the same %s, so it is the prompt itself that shows the level" % other if not prompts["told_apart"] else
                                             "%s would have another number %s" % ("All of them" if prompts["told_apart"] == prompts["questions"] else "%d of them" % prompts["told_apart"], other))


def level_shown(setup: Mapping[str, Any]) -> str:
    """The run's level for a reader. At the template's own default with the name of it, where the template showed that."""
    level, words = batches.level_of(setup) if setup.get("reasoning") else batches.ON, "the template's default"
    default = ((setup.get("reasoning_confirmed") or {}).get(TEMPLATE) or {}).get("rendered_like")
    said = batches.level_words(level)
    return said.replace(words, "%s, rendered like %s" % (words, " and ".join("`%s`" % name for name in default))) if default and level == batches.TEMPLATES_OWN else said


def _confirmed_words(setup: Mapping[str, Any]) -> str:
    seen = setup["reasoning_confirmed"].get(TEMPLATE) or {}
    names = lane.level_names_words(seen if seen.get("unknown_name") else None)
    return _proof_words(setup) + (". %s" % names if names else "")


def _proof_words(setup: Mapping[str, Any]) -> str:
    held, level = setup["reasoning_confirmed"], level_shown(setup)
    if held["kind"] == FIXED:
        return "%s. It has one fixed mode with nothing to select, and the server's prompt is the one of that mode" % level
    if not held["confirmed"]:
        return "%s. NOT CONFIRMED: %s" % (level, "the server's prompt is the same with thinking on and off" if (held.get(TEMPLATE) or {}).get("on_and_off_differ") is False else held["because"].replace("_", " "))
    prompts = held["prompts"]
    return "%s, confirmed: %s%s" % (
        level, "the server's prompt has the words that its template shows at this level alone" if held["kind"] == MARKER else
        "the server's prompt is another one %s" % ("with thinking %s" % held["against"] if held["against"] in (batches.ON, batches.OFF) else "at %s effort" % held["against"]),
        ". All %d questions reached the model as it renders them%s" % (prompts["questions"], _apart_words(held, prompts)) if prompts else "")


def setup_rows(setup: Mapping[str, Any], name_of: Callable[[str], str]) -> List[Tuple[str, str]]:
    """What the setup shows, a label and a short text each: the same in the text report and on the page. Empty for a report from before."""
    if "server_build" not in setup:
        return []
    build, contexts, cache = setup["server_build"], setup["context_tokens"], setup["kv_cache"]
    said = "not recorded whether it is the build that Runner pins" if build["pinned"] is None else "the build that Runner pins" if build["pinned"] else "not the build that Runner pins (%s)" % build["expected"]["runtime"]
    alike = sorted(set(contexts.values()))
    context = "not shown by its server" if not alike else "%s tokens for each place" % format(alike[0], ",") if len(alike) == 1 else ", ".join("%s %s" % (name_of(name), format(size, ",")) for name, size in contexts.items()) + " tokens for each place"
    packages = list(dict.fromkeys(" and ".join("%s %s" % (one["name"], one["version"]) for one in held["packages"]) or held["name"] for held in setup["harnesses"].values()))
    given = setup.get("overrides")
    return [("Server", "%s%s, %s" % (build["ran"]["runtime"], " (%s)" % build["ran"]["build"] if build["ran"]["build"] else "", said)),
            ("Context", context), ("KV cache", _cache_words(cache) if cache else "; ".join("%s: %s" % (name_of(name), _cache_words(one)) for name, one in setup["kv_cache_by_benchmark"].items()) if any(setup["kv_cache_by_benchmark"].values()) else _cache_words(None)),
            *([("Reasoning", _confirmed_words(setup))] if "reasoning_confirmed" in setup else []),
            *([(file_settings.title(setup), file_settings.words(setup))] if file_settings.words(setup) else []),
            *([("Graded by", ", ".join(packages))] if packages else []),
            ("By hand", "not recorded" if given is None else "; ".join(override_words(one, name_of, file_settings.FIELD in setup) for one in given) or NOTHING)]


# How long one task takes --------------------------------------------------------------------------------------

def _real(value: Any) -> Optional[float]:
    return float(value) if type(value) in (int, float) and 0 <= value < math.inf else None


def spread(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    """The median, the time that nine in ten took no longer than, and the longest. A time that is missing ranks as the longest, since a slow one is the
    likeliest to be lost: it can only make a run look slower, and a figure that would rest on it is null."""
    ranked = sorted(math.inf if one is None else one for one in values)
    found = {"median_seconds": statistics.median(ranked), "p90_seconds": ranked[math.ceil(SLOW * len(ranked)) - 1], "longest_seconds": ranked[-1]} if ranked else {}
    return {name: round(found[name], 3) if found.get(name, math.inf) < math.inf else None for name in ("median_seconds", "p90_seconds", "longest_seconds")}


def _reconciled(items: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> Tuple[Optional[List[Mapping[str, Any]]], int]:
    """(the door's records of the answers that were saved, how many others there are). The door notes a reply before the harness has it, so one that the harness
    never saved, or asked for again, has a record too. A record and an answer belong together by the tokens of the question and of the reply, as the server counted
    them. A record of which no saved answer has the lengths is left out. Where more records than answers have the same ones, nothing says which of them the
    answer was, and the first is None."""
    wanted = Counter((item.get("input_tokens"), item.get("output_tokens")) for item in items)
    held = Counter((row.get("prompt_n"), row.get("n")) for row in rows)
    if any(wanted[lengths] and count > wanted[lengths] for lengths, count in held.items()):
        return None, 0
    mine = [row for row in rows if wanted[row.get("prompt_n"), row.get("n")]]
    return mine, len(rows) - len(mine)


WITHHELD, A_ROW_WITHHELD = "more_replies_than_saved_answers_and_nothing_tells_them_apart", "a_benchmark_of_the_run_has_no_figure"


def _figures(unit: str, times: Sequence[Optional[float]], waited: Optional[Sequence[float]], at_once: Optional[int], clock: Optional[str], covers: str, left_out: int = 0,
             withheld: Optional[str] = None) -> Dict[str, Any]:
    """`left_out`: replies of the server that belong to no saved answer. `withheld`: why there are no figures, where the times cannot be told apart."""
    return {"left_out": left_out, "withheld": withheld, "unit": unit, "timed": sum(one is not None for one in times), "without_a_time": sum(one is None for one in times), **spread(times), "at_once": at_once,
            "waited": spread(waited) if waited else None, "clock": clock, "words": covers}


def task_times(folder: Path, report: Mapping[str, Any], unit: str, agent: bool, at_once: Optional[int]) -> Optional[Dict[str, Any]]:
    """`figures` for a row, with its `times` and `waited` as they are, for `of_run`. None where no time is known, or where questions were asked again with a
    larger reply limit: an item then holds its last reply's time alone.

    A question is timed from the request being sent until its whole reply was there. In one queue that is from the moment that the door passed it on to
    the server, and how long it waited before that stands apart. Otherwise a benchmark's tool sends no more at once than the server has places, so none waits.
    """
    if agent:
        times = [_real(row.get("agent_seconds")) for row in report["trials"]]
        tried_again = {(one["task"], one.get("trial")) for one in report.get("set_aside") or []}
        times = [None if (row["task"], row.get("trial")) in tried_again else time for row, time in zip(report["trials"], times)]  # an earlier try took time too
        return any(one is not None for one in times) and {"times": times, "waited": None, "figures": _figures(unit, times, None, at_once, AGENT, "the agent's whole work on a task: its replies and its commands, without setting up and without the tests")} or None
    if any((one.get("asked") or 0) for one in ((report.get("escalation") or {}).get("rungs") or [])[1:]):
        return None
    items, identity = [item for item in report["items"] if "output_tokens" in item], report["identity"]
    benchmark = lane.load_panel(identity["panel_id"])["benchmark"]
    waited, left_out = None, 0  # type: Optional[List[float]], int
    if queue.queued(identity):
        path = folder / "private" / queue.RECORD
        rows = [row for row in (lane._jsonl(path) if path.is_file() else []) if "at_server" in row]
        covers = "from the question going on to the model's server until its whole reply was there"
        mine, left_out = _reconciled(items, rows)
        if mine is None:
            return {"times": [], "waited": None, "figures": _figures(unit, [None] * len(items), None, at_once, DOOR, covers, withheld=WITHHELD)}
        found = [_real(row["ended"] - row["began"]) for row in mine]
        times, waited, clock = [*found, *[None] * (len(items) - len(found))], [row["waited"] for row in mine], DOOR
    else:
        field = "problem_seconds" if benchmark == "scicode" else "seconds"
        times, clock = [_real(item.get(field)) or None for item in items], HARNESS
        covers = {"scicode": "a whole problem: its replies, its tests and the tool's own work"}.get(benchmark) or lane.MULTI_TIMING.get(benchmark) or "from the request being sent until its whole reply was there"
    return {"times": times, "waited": waited, "figures": _figures(unit, times, waited, at_once, clock, covers, left_out)} if any(one is not None for one in times) else None


def of_run(rows: Sequence[Mapping[str, Any]], held: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """The same over every question of the run that has one reply. A conversation, a problem or an agent's task is many replies, and stands on its row alone."""
    single = [(row, held[row["component"]]) for row in rows if row["component"] in held and row.get("time_per_task") and row["time_per_task"]["unit"] == "question"]
    if not single:
        return None
    covers = "from a question being sent until its whole reply was there, over every question with one reply"
    if any(times["figures"]["withheld"] for _, times in single):
        return _figures("question", [None] * sum(row["time_per_task"]["timed"] + row["time_per_task"]["without_a_time"] for row, _ in single), None, None, None, covers, withheld=A_ROW_WITHHELD)
    numbers, clocks = {row["time_per_task"]["at_once"] for row, _ in single}, {row["time_per_task"]["clock"] for row, _ in single}
    waited = [one for _, times in single for one in times["waited"] or [0.0] * len(times["times"])] if DOOR in clocks else None
    return _figures("question", [one for _, times in single for one in times["times"]], waited, numbers.pop() if len(numbers) == 1 else None, clocks.pop() if len(clocks) == 1 else None, covers, sum(times["figures"]["left_out"] for _, times in single))


def seconds_words(value: Optional[float]) -> str:
    return "-" if value is None else "0 s" if value < 0.0005 else "%.0f ms" % (1000 * value) if value < 1 else "%.1f s" % value if value < 100 else "%.0f s" % value if value < 600 else "%.0f min" % (value / 60) if value < 7200 else "%.1f h" % (value / 3600)


def time_rows(summary: Mapping[str, Any]) -> List[Tuple[str, List[str], str]]:
    """(benchmark, [half within, nine in ten within, longest], the rest in words) for each that has its times, and last for all questions together."""
    found = []
    rows = [*summary["components"], *((summary.get("extension") or {}).get("components") or [])]
    for name, one in [(row["name"], row.get("time_per_task")) for row in rows] + [("All questions", summary.get("time_per_task"))]:
        if one:
            many = one["timed"] + one["without_a_time"]
            words = ["%d %s%s" % (many, one["unit"], "" if many == 1 else "s"), "not all with the same number at once" if one["at_once"] is None else "one at a time" if one["at_once"] == 1 else "%d at once" % one["at_once"]]
            if one["waited"] and one["waited"]["longest_seconds"]:
                half, one_of_them = (seconds_words(one["waited"][part]) for part in ("median_seconds", "longest_seconds"))
                words.append("before that half %s, and one waited %s" % ("did not wait" if half == seconds_words(0.0) else "waited %s or less" % half, one_of_them))
            if one["withheld"]:
                found.append((name, ["-"] * 3, "%s, not given: %s" % (words[0], one["withheld"].replace("_", " "))))
                continue
            words += ["%d without a time, counted as the longest" % one["without_a_time"]] if one["without_a_time"] else []
            words += ["%d more repl%s of the server left out, because no saved answer is theirs" % (one["left_out"], "y" if one["left_out"] == 1 else "ies")] if one["left_out"] else []
            words += [one["words"]] if one["unit"] != "question" else []
            found.append((name, [seconds_words(one[part]) for part in ("median_seconds", "p90_seconds", "longest_seconds")], ", ".join(words)))
    return found


TIME_IS = "How long one question took, from being sent until its reply had ended, beside the others that were asked at once"


def time_lines(summary: Mapping[str, Any]) -> List[str]:
    rows = time_rows(summary)
    return ["", "TIME PER TASK  %s." % TIME_IS, "  %-18s %11s %14s %9s" % ("", "half within", "9 of 10 within", "longest"),
            *("  %-18s %11s %14s %9s  %s" % (name, *figures, words) for name, figures, words in rows)] if rows else []
