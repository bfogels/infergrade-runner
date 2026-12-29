"""How long an index run will take, and how many questions it will ask at once, for `plan`. A range with what it rests on, never a bare number.

Two things decide the time, and each is taken from the best that is known:

- **How many tokens are written.** From finished runs of this model file, on any machine: how much a model writes is the model's. Their range is what the
  mean of so many replies can be off by. Otherwise the plan's own guess, times the range that whole runs were seen in (`GUESS_RANGE`).
- **How fast.** In this order, and the words say which it was: a run of this model on matching hardware; on the same kind of machine; the kept short
  measurement on matching hardware; a run on another kind of machine, or the definition's own figures, both with a warning.

What runs one at a time in any run is worked out apart, at a speed of one at a time. Conversations have a second model in their time, so only a run that has
had them says how long they take. What cannot be said is left out, and the words name it.

The short measurement is faster than a run: long replies are written slower, and places stand empty at the end of a benchmark. Finished runs on this machine,
of any model, say which share of it a run keeps. Without one the range goes from every place busy all the time to this bound: a place can only stand empty
while the last reply of a benchmark is written, which is at most one whole reply limit. If the speed report measured writing with a long
context held, the slow end uses that.

A report has no name or serial number of its machine, so another one with the same chip, cards, processors and memory cannot be told from
this one. So the words say "matching hardware" and never "this machine".
`index` is the `capability_index` module, handed in because that module builds on this one.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from infergrade import capability_index_at_once as at_once
from infergrade import capability_index_html as html
from infergrade import capability_index_speed as speed

GUESS_RANGE = {True: (0.3, 2.1), False: (0.3, 2.8)}  # what whole runs wrote against the plan's guess, for the first tier and for a larger one: measured, see `plan`
HERE, KIND, OTHER = "matching hardware", "the same kind of machine", "another kind of machine"
MEASURE_IT = "`infergrade capability-index speed` measures this one in a few minutes"


class Run(NamedTuple):
    folder: Path
    summary: Dict[str, Any]
    where: str
    mine: bool  # of this model file
    speed: Dict[str, Any]  # its `run` part, as in the report


# Which machine -------------------------------------------------------------------------------------

def _cards(seen: Mapping[str, Any]) -> List[Any]:
    return sorted(str(gpu.get("name")) for gpu in seen.get("gpus") or [])


def where(seen: Mapping[str, Any], now: Mapping[str, Any]) -> str:
    """Which of the three another report's machine is, by what the machines say of themselves. Not by the version of the system or of a driver."""
    if seen.get("system") != now.get("system") or _cards(seen) != _cards(now) or not _cards(now) and seen.get("chip") != now.get("chip"):
        return OTHER
    same = all(seen.get(name) is None or now.get(name) is None or seen[name] == now[name] for name in ("machine", "chip", "cpu_count", "memory_bytes"))
    return HERE if same else KIND


# How many at once ----------------------------------------------------------------------------------

def at_once_plan(given: Optional[int], most: Optional[int], usual: int, kind: str, room: Optional[Mapping[str, Any]], readings: Mapping[int, Sequence[float]]) -> Tuple[Optional[int], str]:
    """(the number that a run would use now, or None where only the run finds out, the sentence that says why)."""
    if given:
        return given, "%d, as given" % given if given > 1 else "1, as given"
    if not most:
        return usual, "%d, the usual number here" % usual if usual > 1 else "1, the usual number here"
    memory = "this Mac's" if kind == "metal" else "the cards'"
    fits = (room or {}).get("fits")
    tried = at_once.tried_again(readings, fits or max(readings, default=1))
    if fits and fits < 2:
        return 1, "1: memory holds no more now"
    if len(tried) > 1:
        used = at_once.choice(readings, tried)[0]
        if not fits:
            return used, "%d, the fastest measured on matching hardware, if memory holds it when the run starts" % used
        untried = [count for count in at_once.counts_to_try(fits) if count not in tried]
        return used, "%d, the fastest measured on matching hardware. Memory holds %d now%s" % (used, fits, ", so the run first tries %s too" % " and ".join(map(str, untried)) if untried else "")
    if fits:
        return None, "up to %d, which memory holds now. The run first measures which number is fastest" % fits
    return None, "as many as %s free memory holds when the run starts, at most %d%s" % (memory, most, ". It first measures which number is fastest" if kind == "metal" else "")


# What is known -------------------------------------------------------------------------------------

def _setups(folders: Path) -> List[Tuple[Path, Mapping[str, Any]]]:
    """(folder, setup) of every run beside, without reading the runs themselves."""
    found = []
    for saved in sorted(folders.glob("*/index-run.json")) if folders.is_dir() else ():
        try:
            setup = json.loads(saved.read_text(encoding="utf-8"))["setup"]
            setup["model"]["label"], setup["machine"]["system"]
            found.append((saved.parent, setup))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def by_name(folders: Path, model: Mapping[str, Any]) -> bool:
    """Whether a run beside has this model's label or file name. Only then is it worth reading a whole file for its digest."""
    name = Path(str(model["path"])).name if model.get("path") else None
    return any(setup["model"]["label"] == model["label"] or name and setup["model"].get("file") == name for _, setup in _setups(folders))


def runs_beside(index: Any, folders: Path, model: Mapping[str, Any], now: Mapping[str, Any], sampler: Optional[Mapping[str, Any]] = None) -> Tuple[List[Run], str]:
    """(the finished runs in this folder that help, what to say of a run that has this model's name and is not used). They are those of this
    model file, by its digest and that of the run's file and never by a name, and those of any model on matching hardware or its kind."""
    found, unlike, unknown, otherwise = [], False, False, False
    for folder, setup in _setups(folders):
        theirs, place = setup["model"], where(setup["machine"], now)
        mine = bool(theirs.get("sha256") and theirs.get("sha256") == model.get("sha256"))
        if not mine and theirs["label"] == model["label"]:
            unlike, unknown = unlike or bool(theirs.get("sha256") and model.get("sha256")), unknown or not (theirs.get("sha256") and model.get("sha256"))
        if mine and sampler and theirs.get("sampler_sent") and theirs["sampler_sent"] != sampler:  # another sampler has another speed, and other replies
            mine, otherwise = False, True
        mine = mine and setup.get("protocol", index.PROTOCOL) == index.PROTOCOL  # with thinking the other way it writes another amount
        if not mine and place == OTHER:
            continue
        try:
            summary = index.read_run(folder)
        except (index.IndexError_, OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if not summary["setup"].get("machines") and any(one.get("state") == "complete" and speed.tokens_of(one) for one in summary["components"]):  # not the speeds of several machines together
            found.append(Run(folder, summary, place, mine, (summary.get("speed") or {}).get("run") or {}))
    note = "" if any(one.mine for one in found) else "An earlier run with this name was of another file, so it is not used" if unlike else \
        "An earlier run with this name is not used, because nothing says that it was of the same file" if unknown else \
        "An earlier run of this file was asked with another sampler, so it is not used" if otherwise else ""
    return found, note


def _written(index: Any, run: Run, component: str, last: int) -> Optional[Tuple[float, float]]:
    """(tokens for each question, the standard error of that mean) by the lengths of this run's replies, where these could be as long as the planned ones.
    Of each question's last reply alone: every question is asked once."""
    row = next((one for one in run.summary["components"] if one["component"] == component), None)
    if not row or row.get("state") != "complete" or not row.get("questions") or (row.get("reply_limits_asked") or [None])[-1] != last:
        return None
    try:
        report = json.loads((run.folder / "runs" / component / "report.json").read_text(encoding="utf-8"))
        lengths = [one["tokens"] for one in index.replies_of(report, index.COMPONENTS[component])]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not sum(lengths):
        return None
    each = len(lengths) / row["questions"]  # SciCode has several replies for a question
    spread = statistics.stdev(lengths) if len(lengths) > 1 else 0.0
    return statistics.fmean(lengths) * each, spread / math.sqrt(len(lengths)) * each


def _tokens(index: Any, panels: Mapping[str, str], limits: Mapping[str, Sequence[int]], first_tier: bool, run: Optional[Run]) -> Tuple[float, float, List[str]]:
    """(fewest tokens, most, the benchmarks of which this run says nothing). Without a run every benchmark is a guess."""
    low, high, middle, variance, guessed = 0.0, 0.0, 0.0, 0.0, []
    for component, panel in panels.items():
        spec, questions = index.COMPONENTS[component], index.size_of(component, panel)
        known = _written(index, run, component, limits[component][-1]) if run else None
        if known:
            middle, variance = middle + questions * known[0], variance + (questions * known[1]) ** 2
        else:
            guess = questions * (spec["tokens_guess"] if spec.get("conversations") else min(spec["tokens_guess"], limits[component][-1]))
            low, high = low + guess * GUESS_RANGE[first_tier][0], high + guess * GUESS_RANGE[first_tier][1]
            guessed.append(component)
    aside = 1.96 * math.sqrt(variance)
    return low + max(0.0, middle - aside), high + middle + aside, guessed


# The estimate --------------------------------------------------------------------------------------

def _at(readings: Mapping[int, float], count: Optional[int]) -> Tuple[int, float]:
    """(how many, tokens a second) for this many at once, or for the nearest smaller number that was tried. Without a number, for the fastest."""
    if count is None:
        count = max(readings, key=lambda one: readings[one])
    known = max((one for one in readings if one <= count), default=min(readings))
    return known, readings[known]


def _serial(spec: Mapping[str, Any]) -> bool:
    """Whether a benchmark is asked one at a time whatever the number at once is (`request_for`)."""
    return bool(spec.get("one_at_a_time") or spec.get("conversations"))


def _several(index: Any, run: Run) -> Tuple[Optional[float], Optional[int]]:
    """(tokens a second, how many at once) of that run where it asked several at once, or as many as it could. None for a speed that it does not say, and for
    the number where its benchmarks were asked with different ones."""
    rows = [one for one in run.summary["components"] if one.get("state") == "complete" and speed.tokens_of(one) and not _serial(index.COMPONENTS[one["component"]]) and not index.COMPONENTS[one["component"]].get("agent")]
    alone, told = [one for one in rows if one.get("wall_seconds")], run.summary.get(speed.queue.FIELD) or {}
    shared = [one for one in rows if one.get(speed.queue.FIELD)] if (told.get("whole") or {}).get("seconds") else []
    tokens = sum(map(speed.tokens_of, alone)) + (told["whole"]["output_tokens"] if shared else 0)
    seconds = math.fsum(one["wall_seconds"] for one in alone) + (told["whole"]["seconds"] if shared else 0)
    counts = {one.get("slots") for one in alone + shared}
    return tokens / seconds if tokens and seconds else None, counts.pop() if len(counts) == 1 else None


def expect(index: Any, panels: Mapping[str, str], limits: Mapping[str, Sequence[int]], first_tier: bool, count: Optional[int],
           runs: Sequence[Run], readings: Mapping[int, float], holding: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """{"seconds": (low, high), "rests_on", "words"} for these benchmarks, or None where nothing says it. Agent tasks are never in it, and the words name what else is not."""
    panels = {name: panel for name, panel in panels.items() if not index.COMPONENTS[name].get("agent")}
    together = {name: panel for name, panel in panels.items() if not _serial(index.COMPONENTS[name])}
    mine = [one for one in runs if one.mine]

    def tokens(those: Mapping[str, str], run: Optional[Run] = None) -> Tuple[float, float, List[str]]:
        return _tokens(index, those, limits, first_tier, run)

    def one_by_one(run: Optional[Run], alone: Optional[Tuple[float, float]]) -> Tuple[float, float, List[str]]:
        """(low, high, what is left out) in seconds of the work that runs one at a time: as this run took it, with a customer's time in it, or at the speeds `alone` (fast, slow)."""
        low, high, out = 0.0, 0.0, []
        for name, panel in panels.items():
            if name in together:
                continue
            row = next((one for one in run.summary["components"] if one["component"] == name), {}) if run else {}
            fewest, most, guessed = tokens({name: panel}, run)
            if not guessed and row.get("wall_seconds") and speed.tokens_of(row):
                each = row["wall_seconds"] / speed.tokens_of(row)
                low, high = low + fewest * each, high + most * each
            elif alone and not index.COMPONENTS[name].get("conversations"):
                low, high = low + fewest / alone[0], high + most / alone[1]
            else:
                out.append(name)
        return low, high, out

    def told(low: float, high: float, out: Sequence[str], rests_on: str, words: str) -> Optional[Dict[str, Any]]:
        if len(out) == len(panels):
            return None
        said = ["%s: %s" % (index.COMPONENTS[name]["name"], "the time of the second model that plays the customer is not known" if index.COMPONENTS[name].get("conversations") else
                            "it runs one at a time, and how fast that is was not measured") for name in out]
        return {"seconds": (low, high), "rests_on": rests_on, "left_out": list(out), "words": words + "".join(". Without " + one for one in said)}

    alone_here = (readings[1], readings[1] * (min(1.0, holding["one_at_a_time"] / readings[1]) if holding.get("one_at_a_time") else 1.0)) if 1 in readings else None

    def by_run(run: Run) -> Optional[Tuple[int, float, float, List[str], str]]:
        """(how many benchmarks it says nothing of, low, high, what is left out, what to say of the number at once) at the speeds of this run."""
        rate, then = _several(index, run)
        fewest, most, guessed = tokens(together, run)
        said, near = "", run.where != OTHER
        if together:
            if not rate:
                return None
            if count and then != count:
                if near and count in readings and then in readings:
                    rate, said = rate * readings[count] / readings[then], ", scaled from %d to %d at once by the measurement on matching hardware" % (then, count)
                elif near and count in readings:
                    return None  # that measurement is a speed for this very number
                else:
                    said = ". It asked %s at once then and this one asks %d%s" % (then or "several numbers", count, ", for which no speed is known, so it can be far off" if near else "")
            elif not count:
                said = ". It asked %s at once then" % (then or "several numbers")
        low, high, out = one_by_one(run, alone_here if near and alone_here else (rate, rate) if rate and then == 1 else None)
        silent = guessed + [name for name in panels if name not in together and _written(index, run, name, limits[name][-1]) is None]
        return None if len(silent) == len(panels) else (len(silent), low + (fewest / rate if together and rate else 0.0), high + (most / rate if together and rate else 0.0), out, said)

    def by_runs(those: Sequence[Run], rests_on: str, words: str) -> Optional[Dict[str, Any]]:
        ranges = [found for found in map(by_run, those) if found]
        fullest = [one for one in ranges if one[0] == min(ranges)[0]]  # a run of two benchmarks says little beside one of all four
        if not fullest:
            return None
        said = list(dict.fromkeys(one[4] for one in fullest if one[4]))
        return told(min(one[1] for one in fullest), max(one[2] for one in fullest), fullest[0][3], rests_on, (words % ("run" if len(fullest) == 1 else "%d runs" % len(fullest)) if "%s" in words else words) + "".join(said))

    for place, rests_on, words in ((HERE, "run_on_matching_hardware", "from this model's %s on matching hardware"), (KIND, "run_on_the_same_kind", "from this model's %s on the same kind of machine")):
        found = by_runs([one for one in mine if one.where == place], rests_on, words)
        if found:
            return found
    if readings:
        known, fast = _at(readings, count)
        written = [found for found in (tokens(together, one) for one in mine) if len(found[2]) < len(together)]
        fewest, most = (min(one[0] for one in written), max(one[1] for one in written)) if written else tokens(together)[:2]
        low, high, out = one_by_one(next((one for one in mine if one.where != OTHER), None), alone_here)
        words = "from the speed measured on matching hardware%s" % (" and how much this model wrote in an earlier run" if written else ". No run of this model yet, so how much it writes is a guess")
        shares = []
        for run in runs:
            rate, then = _several(index, run)
            burst = (readings if run.mine else _own_readings(run)).get(then) if then else None
            if run.where != OTHER and rate and burst and together and _as_long(run, together, limits):
                shares.append(rate / burst)
        if shares:
            return told(low + fewest / fast / max(shares), high + most / fast / min(shares), out, "measurement_on_matching_hardware", words)
        slow = fast * _slower(readings, holding)
        waits = sum((known - 1) * limits[name][-1] / slow for name in together)  # a place stands empty only while a benchmark's last replies are written, and none is longer than its limit
        return told(low + fewest / fast, high + most / slow + waits, out, "measurement_on_matching_hardware", words + ("" if holding else ". It can take longer, as long replies are slower than this short measurement"))
    found = by_runs(mine, "run_on_another_kind", "as on %s, where this model ran" % html.machine_of(mine[-1].summary["setup"]["machine"]).replace("%", "%%")) if mine else None
    if found:
        return {**found, "words": "%s. This is another kind of machine, so it can be far off. %s" % (found["words"], MEASURE_IT)}
    speeds = (index.DEFINITION.get("reply_limits") or {}).get("tokens_a_second") or {}
    if speeds.get("one_at_a_time") and speeds.get("several_at_once"):
        rate = speeds["one_at_a_time"] if count == 1 else speeds["several_at_once"]
        fewest, most, _ = tokens(together)
        low, high, out = one_by_one(None, (speeds["one_at_a_time"],) * 2)
        return told(low + fewest / rate, high + most / rate, out, "another_kind_and_model", elsewhere(str(speeds.get("measured_on") or "another machine").rsplit(": ", 1)[-1]))
    return None


def elsewhere(there: str) -> str:
    return "at the speed of %s. No speed was measured here, so it can be far off. %s" % (there, MEASURE_IT)


def _as_long(run: Run, panels: Mapping[str, str], limits: Mapping[str, Sequence[int]]) -> bool:
    """Whether that run's replies could be as long as the planned ones: with short replies a run keeps more of the measured speed."""
    asked = [one["reply_limits_asked"][-1] for one in run.summary["components"] if one.get("reply_limits_asked")]
    return bool(asked) and min(asked) >= min(limits[name][-1] for name in panels)


def _own_readings(run: Run) -> Dict[int, float]:
    """The short measurement before that run itself, by its report."""
    before = run.summary["speed"].get("before") or {}
    return {one["at_once"]: one["tokens_per_second"] for one in before.get("several") or []}


def _slower(readings: Mapping[int, float], holding: Mapping[str, Any]) -> float:
    """What is left of the measured speed with a long context held, by the speed report. 1 where that was not measured."""
    if holding.get("together") and holding["at_once"] in readings:
        return min(1.0, holding["together"] / readings[holding["at_once"]])
    return min(1.0, holding["one_at_a_time"] / readings[1]) if holding.get("one_at_a_time") and 1 in readings else 1.0


def span(low: float, high: float) -> str:
    """Two times as a person says them: "25 to 40 min", "50 min to 2.1 h", "1.5 to 3 h"."""
    def said(seconds: float) -> Tuple[str, str]:
        minutes = seconds / 60
        if minutes >= 90 or minutes >= 60 and high >= 5400:
            return ("%.0f" if minutes >= 600 else "%.1f") % (minutes / 60), "h"
        return "%d" % max(1, 5 * round(minutes / 5) if minutes >= 12.5 else round(minutes)), "min"
    (first, unit), (last, other) = said(low), said(high)
    first, last = (value[:-2] if value.endswith(".0") else value for value in (first, last))
    if (first, unit) == (last, other):
        return "%s %s" % (last, other)
    return "%s%s to %s %s" % (first, "" if unit == other else " " + unit, last, other)
