"""How many questions at once: a short measurement of the model server on this machine, below the ceiling that memory sets.

This is a setup measurement. It says how fast this server build writes this model file on this machine with so many requests at once,
and nothing about the model: neutral prompts of its own, a fixed number of tokens with the end of the text ignored, no answer read,
kept, graded or shown. It is made on a server of its own before a benchmark's server is started. No benchmark's request is touched.

Why measure: memory says how many fit, not how many are fast. An engine can have other code for small batches than for larger ones, so
that one more place makes every step much slower. Where that happens depends on the engine, the quantization and the machine.

- **Which numbers are tried** (`counts_to_try`). The powers of two up to the ceiling, and the ceiling. Engines change their code at a batch
  size, commonly a power of two. Between two such edges a step costs the same amount more for each place, so the tokens a second rise
  up to the edge: only the edges and the ceiling can win. Where the ceiling loses to the edge below it, so does every number between them: each writes
  less than the ceiling when full, and less than the ceiling does with one place idle.
- **How** (`readings_of`). A burst for each number, in neighbouring places; the first round is thrown away; then rounds in turn, every
  other one backwards, so that a drift of the machine falls on all numbers alike.
- **What is written.** Each place has another prompt and another seed, and each round others again, as the places of a run write different texts. For
  a model with experts that matters: with one text in every place they all use the same few. In a round every number gets the same texts in
  its first places, so that the numbers are compared on the same work. All of it follows from one fixed seed (`first_seed`), so a measurement can be repeated exactly.
- **With which sampler.** One of the measurement's own (`SAMPLER`), whatever the run's is. On the processor the places are sampled one after another while
  the model waits, so a sampler should add about the same time to each token at every number at once, and leave their order as it is. So it was on the machines it was
  tried on. That is an observation and no law: where two numbers lie close, another sampler can make another one win. One
  without a top_k limit can cost another amount for each text, and that hides real differences. So the readings rank the numbers, and are NOT the
  speed that a run has with the model's sampler, which can be much lower.
- **Which wins** (`choice`). From the smallest on, a larger number has to write more when full, by more than the repeats of this same measurement
  differ (two standard errors of a difference), and with one place idle still as much as the smaller one when full: a run is not full all the time.
- **When it ends.** When two rounds after each other give the same number, after three rounds or more. If that does not happen the machine
  was too unsteady, nothing is kept, and the memory rule stands. It stands too where the machine is busy or the server does not start.

The result is kept beside the prepared harnesses and used again until something that it depends on changes (`key_of`).
See "Questions at once, and memory" in docs/capability-index.md.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
from pathlib import Path
import statistics
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error

from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import split_model
from infergrade.atomic_json import write_json_atomic
from infergrade.process_locks import file_lock

VERSION = "infergrade.at_once_measurement.v3"  # v1 gave every place the same prompt and seed, v2 used the run's sampler
KEPT = "at-once"  # the folder in the harness cache
NOT_FASTER, ONE_IDLE = "not_faster_when_full", "slower_with_one_place_idle"  # what was said against a larger number
RANKS_ONLY = "with the measurement's own sampler, to rank the numbers and not as the speed of a run"  # said wherever the readings are
MEASURED, THIS_MACHINE = "fastest_measured", "measured_on_this_machine"  # a row's `because` and `chosen_by`

# PROVISIONAL, all of them: no sweep on a larger Mac has settled them yet. Each is an argument of `measured`, part of the key of a kept
# result, and an option of `capability-index measure-at-once`, which is also the way to get the readings that would settle them.
POWERS, EVERY = "powers_of_two_and_the_ceiling", "every_number"
ONE_SERVER, ONE_EACH = "one_server_with_the_ceilings_places", "a_server_for_each_number"
# top_k first leaves 40 tokens to weigh, so this costs little and the same for every text. Greedy was no cheaper (it looks at every token too) and can end in a
# loop, with one text in every place after all. At this temperature the texts stay as different as a run's. Every setting is named, so that no model file fills one in.
SAMPLER: Dict[str, Any] = {**lane.NEUTRAL, **lane.OPEN, "temperature": 0.8, "top_k": 40, "samplers": list(lane.SAMPLER_ORDER)}
SETTINGS: Dict[str, Any] = {
    "counts": POWERS,        # EVERY tries each number from 1 to the ceiling
    "tokens": 128,           # that each request of a burst writes: how long a reading has to be before the order of the numbers stops changing
    "servers": ONE_SERVER,   # whether some places of a larger server read like a server with only so many places
    "rounds": 3, "most_rounds": 6,
    "texts": "another_prompt_and_seed_for_each_place_and_round", "first_seed": 1, "sampler": SAMPLER,
    "seconds": 300}          # for the whole measurement, loading included. Then what is there decides, or the memory rule
# One for each place that a run can have. Of several kinds, because a text's kind decides which experts a model with experts uses. They are ours, are part of no
# benchmark, and nobody reads what is written to them.
PROMPTS = (
    "Write a long, plain description of an ordinary day in a small town by the sea. Go through the day hour by hour.",
    "Explain step by step how to repair a flat bicycle tyre, and what can go wrong at each step.",
    "Write a small program that keeps a list of books and prints it sorted by author. Explain every part of it.",
    "Add the whole numbers from 1 to 60 one after another and write down the sum after each step.",
    "Write a conversation between two neighbours who plan a garden together.",
    "Make a long table of kitchen tools, with what each one is for and how to clean it.",
    "Describe how water moves from the sea to the mountains and back, in as much detail as you can.",
    "Write a letter to a friend about moving to another city, and what you will miss.",
    "List arguments for and against starting school later in the morning, and weigh them.",
    "Schreibe eine lange Beschreibung eines Marktes am Samstagmorgen.",
    "Explain what a prime number is, and check every number from 2 to 80.",
    "Write a story about a lighthouse keeper who finds an old map.",
    "Draw up a detailed plan for painting a room, with materials, order and times.",
    "Escribe una explicación larga de cómo se hace el pan en casa.",
    "Compare trains, buses and bicycles for getting to work, point by point.",
    "Write a function that turns a date into the day of the week, test it with ten dates and show the working.")
# A server that was just stopped can leave the memory pressure raised for a while. The benchmark that follows waits for the same look, and much longer.
GRACE_SECONDS = 120


def counts_to_try(ceiling: int, rule: str = POWERS) -> List[int]:
    if rule == EVERY:
        return list(range(1, ceiling + 1))
    return sorted({ceiling, *(2 ** power for power in range(ceiling.bit_length()) if 2 ** power <= ceiling)})


def needed(candidates: Sequence[int]) -> List[int]:
    """The numbers that need a reading to choose among these: each of them, and one fewer than each but the smallest (see `choice`)."""
    return sorted({*candidates, *(count - 1 for count in candidates if count > min(candidates))})


def choice(readings: Mapping[int, Sequence[float]], candidates: Sequence[int]) -> Tuple[int, float, List[Dict[str, Any]]]:
    """(the number that wins, the share that has to lie between two medians to tell them apart, what was said against each larger one).

    `readings` has tokens a second in each round. From the smallest on, a larger number takes the place of the one that stands if it passes both tests:

    - **when full** it writes more, by more than the repeats of this measurement differ from each other. The spread is one figure for all numbers,
      the median of theirs, so that one disturbed burst does not decide;
    - **with one place idle** it still writes at least as much as the one that stands writes when full. A run is not full all the time: at the end of
      a benchmark every number is passed on the way down, and a place waits between two questions. A number that is faster only while nothing is idle
      loses that again.

    Where the two disagree the smaller number stands. What was said against a number is there for the candidates alone. One that was measured as one fewer than a
    candidate has its readings and no entry."""
    medians = {count: statistics.median(readings[count]) for count in needed(candidates)}
    used = [readings[count] for count in medians]
    spread = statistics.median(statistics.stdev(found) / statistics.fmean(found) if len(found) > 1 else 0.0 for found in used)
    apart, stands, against = 2 * spread * math.sqrt(2 / min(map(len, used))), min(candidates), []
    for count in sorted(candidates)[1:]:
        full, idle = medians[count] / medians[stands] - 1, medians[count - 1] / medians[stands] - 1
        why = NOT_FASTER if full <= apart else ONE_IDLE if idle < 0 else None
        if why:
            against.append({"at_once": count, "than": stands, "faster_when_full": round(full, 4), "faster_with_one_idle": round(idle, 4), "because": why})
        else:
            stands = count
    return stands, apart, [one for one in against if one["at_once"] > stands]


def against_words(used: int, against: Sequence[Mapping[str, Any]]) -> str:
    """Why no larger number, by the fastest of those that were tried: which of the two tests decided."""
    if not against:
        return "%d at once was the fastest, also with one place idle" % used
    one = max(against, key=lambda entry: entry["faster_when_full"])
    if one["because"] == ONE_IDLE:
        return "%d at once was %.1f%% faster with every place busy, but slower than %d with one place idle, so %d" % (one["at_once"], 100 * one["faster_when_full"], one["than"], used)
    if one["faster_when_full"] < 0:
        return "%d at once was %.1f%% slower than %d with every place busy, so %d" % (one["at_once"], -100 * one["faster_when_full"], one["than"], used)
    return "%d at once was not faster than %d by more than these readings differ, so %d" % (one["at_once"], one["than"], used)


class _Over(Exception):
    """The time for the measurement is over, or the run was stopped."""


# One burst ------------------------------------------------------------------------------------------

def _drawn(*parts: Any) -> int:
    """A number that follows from these alone, the same on every machine and in every version of Python."""
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "big") % lane.MAX_SEED


def texts(first_seed: int, turn: int) -> List[Tuple[str, int]]:
    """(prompt, seed) of each place in this round: every prompt once, in an order of the round's own."""
    order = sorted(range(len(PROMPTS)), key=lambda number: _drawn(first_seed, turn, "prompt", number))
    return [(PROMPTS[number], _drawn(first_seed, turn, "seed", place)) for place, number in enumerate(order)]


def burst(base: str, sampler: Mapping[str, Any], count: int, tokens: int, timeout: float, written: Sequence[Tuple[str, int]]) -> float:
    """Tokens a second of `count` requests at once in the first `count` places, each with its own of the texts to be `written`: each place's own speed by the server's timings, added up."""
    found: List[Optional[float]] = [None] * count
    together = threading.Barrier(count)

    def ask(place: int) -> None:
        with contextlib.suppress(threading.BrokenBarrierError, OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            together.wait(10)
            timings = lane._http_json(base + "/completion", {
                "prompt": written[place][0], "n_predict": tokens, "ignore_eos": True, "id_slot": place, "cache_prompt": False, "seed": written[place][1], **sampler}, timeout=timeout)["timings"]
            if timings["predicted_n"] == tokens:
                found[place] = 1000 * tokens / timings["predicted_ms"]
    threads = [threading.Thread(target=ask, args=(place,), daemon=True) for place in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if None in found:
        raise lane.HarnessError("the server did not answer every request of the measurement as asked")
    return math.fsum(speed for speed in found if speed is not None)


def readings_of(candidates: Sequence[int], settings: Mapping[str, Any], server: Callable[[int], Any], deadline: float,
                stopped: Callable[[], Any] = lambda: None) -> Tuple[Dict[int, List[float]], bool]:
    """(tokens a second for each number in each round, whether two rounds after each other gave the same number). `server(places)` is a context
    that starts one and gives its address. The first burst of each number on a server is short and thrown away: the engine builds its code for it then."""
    counts = needed(candidates)
    readings: Dict[int, List[float]] = {count: [] for count in counts}
    picks: List[int] = []

    def ask(base: str, count: int, tokens: int, turn: int) -> float:
        left = deadline - time.monotonic()
        if left <= 0 or stopped():
            raise _Over()
        return burst(base, settings["sampler"], count, tokens, left, texts(settings["first_seed"], turn))

    with contextlib.ExitStack() as stack, contextlib.suppress(_Over):
        lent = stack.enter_context(server(max(counts))) if settings["servers"] == ONE_SERVER else None
        for count in counts if lent else ():
            ask(lent, count, max(16, settings["tokens"] // 4), 0)
        for turn in range(settings["most_rounds"]):
            taken = {}
            for count in counts if turn % 2 else reversed(counts):
                if lent:
                    taken[count] = ask(lent, count, settings["tokens"], turn + 1)
                else:  # one after another: together they would share the machine and its memory
                    with server(count) as base:
                        ask(base, count, max(16, settings["tokens"] // 4), 0)
                        taken[count] = ask(base, count, settings["tokens"], turn + 1)
            for count, speed in taken.items():  # whole rounds only
                readings[count].append(speed)
            picks.append(choice(readings, candidates)[0])
            if len(picks) >= max(2, settings["rounds"]) and picks[-1] == picks[-2]:
                return readings, True
    return readings, False


# Kept results --------------------------------------------------------------------------------------

def key_of(request: Mapping[str, Any], machine: Mapping[str, Any], settings: Mapping[str, Any]) -> Dict[str, Any]:
    """Everything that a kept result depends on. A change in any of it asks for a new measurement. The run's sampler is not in it, since none of it is used: one
    measurement serves every sampler of a model file. Nor is the level of reasoning: the server is started with it as the run's is, and it changes how much is
    written and not how fast. Where the server samples is, because the card does it as part of the model's step."""
    server = request["server"]
    return {"version": VERSION, "machine": {name: machine.get(name) for name in ("accelerator", "system", "machine", "os", "chip", "gpus", "cpu_count", "memory_bytes")},
            **split_model.digest_field(request["model"], "model_"), "server_sha256": server["binary_sha256"], "beside_server_sha256": lane._libraries_digest(Path(server["binary"])),
            "context_tokens": server["context_tokens"], "gpu_layers": server["gpu_layers"], "sampled_on_card": card_sampling.asked(request), **({lane.kv_cache.FIELD: server[lane.kv_cache.FIELD]} if lane.kv_cache.FIELD in server else {}),
            "settings": dict(settings), "prompts_sha256": lane._digest(PROMPTS)}


def _place(folder: Path, key: Mapping[str, Any]) -> Path:
    return folder / ("%s.json" % lane._digest(key)[:32])


def _kept(folder: Path, key: Mapping[str, Any]) -> Dict[str, Any]:
    """What is kept for this key, with every number that was ever tried under it. Empty where nothing is, or where the file cannot be trusted."""
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        found = lane._load(_place(folder, key))
        readings = {int(count): [float(speed) for speed in speeds] for count, speeds in found["readings"].items()}
        if found["key"] == key and readings and all(speeds and all(speed > 0 and math.isfinite(speed) for speed in speeds) for speeds in readings.values()):
            return {"readings": readings, "seconds": float(found["seconds"]), "measured": str(found["measured"])}
    return {}


# The choice ----------------------------------------------------------------------------------------

def busy(shared: bool = False) -> Optional[str]:
    """Why the machine cannot be measured now, by the lane's own look, or None. Looked for a moment longer only, and never waited for."""
    until = time.monotonic() + GRACE_SECONDS
    while True:
        problem = lane.readiness_problem(lane.machine_sample(), not shared and lane.competing_benchmark())
        if not problem or time.monotonic() > until:
            return problem
        time.sleep(2)


def kept(request: Mapping[str, Any], ceiling: int, machine: Mapping[str, Any], cache: Path, settings: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """For `plan`, which starts no server: {"used", "measured", "untried"} from the readings that `measured` would find kept, or None where it would find none that
    choose. `untried`: the numbers up to `ceiling` that a run would still measure first."""
    settings = {**SETTINGS, **(settings or {})}
    counts, found = counts_to_try(ceiling, settings["counts"]), {}  # type: ignore[var-annotated]
    with contextlib.suppress(lane.HarnessError, OSError, ValueError):
        found = _kept(cache / KEPT, key_of(request, machine, settings))
    readings = found.get("readings") or {}
    known = [count for count in counts if count in readings and (count == counts[0] or count - 1 in readings)]
    if len(known) < 2 or known[0] != counts[0]:
        return None
    return {"used": choice(readings, known)[0], "measured": found["measured"], "untried": [count for count in counts if count not in known]}


def measured(request: Mapping[str, Any], ceiling: int, machine: Mapping[str, Any], cache: Path, say: Callable[[str], None], *, afresh: bool = False,
             locked: bool = False, settings: Optional[Mapping[str, Any]] = None, most: Optional[int] = None, gate: Optional[Callable[[int, int], lane.Go]] = None) -> Dict[str, Any]:
    """{"used", "tried", "seconds", "kept", ...} for the most that memory allows, or {"not_measured": why}. Never raises for a machine or a server that
    cannot be measured; a stop is the lane's own "interrupted" error. `request` is a benchmark's, for the model, the server and the context of one
    question: nothing that it asks is asked here, and its sampler is not used. `locked`: the caller holds the lane's lock already.
    `most`: numbers above it are left out, for a ceiling that was given by hand and that memory does not hold.
    `gate(places, context)`: the memory gate's answer for each server that is started here. Where there is no room, nothing was measured."""
    settings = {**SETTINGS, **(settings or {})}
    counts = [count for count in counts_to_try(ceiling, settings["counts"]) if not most or count <= most]
    if len(counts) < 2:
        return {"not_measured": "memory allows one at a time, so there is nothing to choose"}
    folder, began = cache / KEPT, time.monotonic()
    try:
        key = key_of(request, machine, settings)
        found = {} if afresh else _kept(folder, key)
        earlier = found.get("readings") or {}
        # The free memory, and with it the ceiling, is another one from run to run. Then only the numbers without their readings are tried, beside the
        # best of those that have them, so that a kept result grows and is not made again.
        known = [count for count in counts if count in earlier and (count == counts[0] or count - 1 in earlier)]
        trying = [count for count in counts if count not in known]
        trying = sorted({*trying, choice(earlier, known)[0]}) if trying and counts[0] in known else trying
        if trying:
            problem = busy()
            if problem:
                return {"not_measured": problem}
            cache.mkdir(parents=True, exist_ok=True, mode=0o700)
            say("measuring how many at once this server writes fastest: %s. Each place writes a text of its own, with its own seed. A setup measurement, not a result about the model. Its readings are %s" % (", ".join(map(str, needed(trying))), RANKS_ONLY))
            with contextlib.ExitStack() as stack:
                if not locked:
                    stack.enter_context(file_lock(cache / "benchmark.lock", blocking=False, busy_message="Another public benchmark run is active."))
                stop, scratch = stack.enter_context(lane._Stop()), Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ig-at-once-")))
                deadline = began + settings["seconds"]

                @contextlib.contextmanager
                def server(places: int) -> Any:
                    port = lane._free_port()
                    with lane.serving(request, port, places, lane._base_env({"HOME": str(scratch)}), scratch / "server.log", scratch, go=gate(places, request["server"]["context_tokens"]) if gate else None) as process:
                        lane._wait_ready("http://127.0.0.1:%d/health" % port, process, stop, deadline, lambda: None)
                        yield "http://127.0.0.1:%d" % port
                try:
                    readings, settled = readings_of(trying, settings, server, deadline, lambda: stop.reason)
                except lane.HarnessError:
                    if not stop.reason:
                        raise
                if stop.reason:
                    raise lane.HarnessError("interrupted while the server was measured")
            if not settled:
                return {"not_measured": "the readings did not settle on one number in %d s: %s (tokens a second %s)" % (time.monotonic() - began, in_words(readings), RANKS_ONLY),
                        "tried": shown(readings), "readings_are": RANKS_ONLY, "seconds": round(time.monotonic() - began, 1)}
            found = {"key": key, "readings_are": RANKS_ONLY, "readings": {**(found.get("readings") or {}), **readings}, "seconds": round(time.monotonic() - began, 1), "measured": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with contextlib.suppress(OSError):  # a result that cannot be kept is still a result
                folder.mkdir(exist_ok=True, mode=0o700)
                write_json_atomic(str(_place(folder, key)), found)
        readings = {count: found["readings"][count] for count in needed(counts)}
        used, apart, against = choice(readings, counts)
        return {"used": used, "ceiling": ceiling, "tried": shown(readings), "told_apart_from": round(apart, 4), "against": against, "words": against_words(used, against), "seconds": found["seconds"], "measured": found["measured"], "kept": not trying,
                "context_tokens": request["server"]["context_tokens"], "texts": settings["texts"], "first_seed": settings["first_seed"],
                "sampler": settings["sampler"], "readings_are": RANKS_ONLY}
    except lane.HarnessError as error:
        if str(error).startswith("interrupted"):
            raise
        return {"not_measured": str(error).replace("; see private/server.log", "")}
    except RuntimeError as error:  # the lane's lock
        return {"not_measured": str(error)}
    except (OSError, ValueError, urllib.error.URLError) as error:
        return {"not_measured": "the measurement could not be made (%s)" % type(error).__name__}


def when_measured(chosen: Mapping[str, Any]) -> str:
    """For a report's reader, of a row's `at_once_chosen`: whose measurement chose the number, and when that was. A report from before this was recorded says only when."""
    when = chosen.get("measured_at") or (chosen.get("measurement") or {}).get("measured") or "at a time that was not recorded"
    return "%s, %s" % ({"this_run": "Measured by this run", "an_earlier_measurement": "Kept from an earlier measurement"}.get(str(chosen.get("measured_by")), "Measured"), when)


def shown(readings: Mapping[int, Sequence[float]]) -> List[Dict[str, Any]]:
    return [{"at_once": count, "tokens_per_second": round(statistics.median(found), 1), "readings": [round(speed, 1) for speed in found]} for count, found in sorted(readings.items()) if found]


def in_words(readings: Mapping[int, Sequence[float]]) -> str:
    return tried_words(shown(readings))


def tried_words(tried: Sequence[Mapping[str, Any]]) -> str:
    """"4 at once 277, 8 at once 421" tokens a second."""
    return ", ".join("%d at once %.0f" % (one["at_once"], one["tokens_per_second"]) for one in tried)


def settled_by(why: Mapping[str, Any], found: Mapping[str, Any]) -> Dict[str, Any]:
    """A row's `at_once_chosen`: the memory rule's own entry, with what the measurement made of it."""
    if "used" not in found:
        return {**why, "measurement": dict(found)}
    return {**why, "used": found["used"], "because": MEASURED, "chosen_by": THIS_MACHINE, "measurement": {name: value for name, value in found.items() if name != "used"}}
