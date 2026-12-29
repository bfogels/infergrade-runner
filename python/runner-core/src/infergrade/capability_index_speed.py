"""Speed alone: how fast this machine serves one model file. `infergrade capability-index speed`, and the speed section of an index run's report.

It is a measurement of a setup and says nothing about what the model can do: no benchmark's question is sent, and nothing that is written is read,
kept or graded. Every figure is the server's own (`timings` in llama-server's answers), so the time that a request spends on the way is in none.

- **Tokens a second, one at a time and with several at once**, are the kept measurement that a run makes to choose its number at once
  (`capability_index_at_once`). It is used where it is there, made where it is not, and never made twice.
- **How fast a prompt is read, and the time to the first token**, at a short and at a long prompt (`probe`). The server's clock for a prompt
  ends when the first token is there, so one reading gives both.
- **Writing with a long context held.** Every token costs more the more tokens a place holds. Each place reads a long prompt first. Then all of them
  write together, going on from what they hold, so that no reading falls into the time.

The prompts are the neutral ones of the measurement at once, repeated until they are as long as asked. Results are kept beside the prepared harnesses
until something that they depend on changes. The report's JSON has a list of `setups`, today always one, so that a report on several fits into it.

`index` is the `capability_index` module, handed in because that module builds on this one.
"""
from __future__ import annotations

import contextlib
from html import escape
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error

from infergrade import capability_index_at_once as at_once
from infergrade import capability_index_html as html
from infergrade import public_harness as lane
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_kv_cache as kv_cache
from infergrade import public_harness_queue as queue
from infergrade.atomic_json import write_json_atomic

VERSION = "infergrade.speed_report.experimental_1"
PROBE = "infergrade.speed_probe.v1"
KEPT, REPORT = "speed", "speed-report"  # the folder in the harness cache, and the name of the report's three files
ENGINE = "llama.cpp"  # by the name that the engine has on the branch that adds a second one (feat/engine-vllm)
SETTINGS: Dict[str, Any] = {"short": 512, "long": 8192, "tokens": 128, "rounds": 3, "seconds": 300}  # tokens of the two prompts, tokens written, readings of the short prompt
GOES_ON = 64  # tokens: a place that goes on from what it holds reads next to nothing. With more than this the server read its prompt again
MOST = 16  # at once: the most that a run asks
# The prompts go to the server as they are, without a chat template, which is where thinking is switched. So neither way was in force.
THINKING = {"mode": "not_in_force", "words": "neither on nor off: plain prompts without the chat template. It changes how much is written, not how fast"}
HOW = {"reference_v1": "on", "paired_v1": "off"}  # thinking, by the protocol that a run was asked with
WHAT = "A measurement of this setup. It says nothing about what the model can do."


# The measurement -----------------------------------------------------------------------------------

def _asks(base: str, request: Mapping[str, Any], place: int, prompt: Sequence[int], tokens: int, left: float) -> Dict[str, float]:
    """The server's timings of one request in this place. Afterwards the place holds this prompt, so that a longer one can go on from it."""
    body = {**at_once._body(request, tokens, place, ("", 1)), "prompt": list(prompt), "cache_prompt": True}
    timings = lane._http_json(base + "/completion", body, timeout=max(1.0, left))["timings"]
    return {name: float(timings[name]) for name in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms")}


def _together(base: str, request: Mapping[str, Any], prompts: Sequence[Sequence[int]], tokens: int, left: float) -> Optional[float]:
    """Tokens a second of all these places at once, each going on from what it holds. None where one of them read its prompt again."""
    found: List[Optional[Dict[str, float]]] = [None] * len(prompts)
    barrier = threading.Barrier(len(prompts))

    def ask(place: int) -> None:
        with contextlib.suppress(threading.BrokenBarrierError, OSError, ValueError, KeyError, TypeError):
            barrier.wait(10)
            found[place] = _asks(base, request, place, prompts[place], tokens, left)
    threads = [threading.Thread(target=ask, args=(place,), daemon=True) for place in range(len(prompts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not all(one and one["prompt_n"] <= GOES_ON and one["predicted_n"] == tokens and one["predicted_ms"] > 0 for one in found):
        return None
    return math.fsum(1000 * tokens / one["predicted_ms"] for one in found if one)


def probe_key(request: Mapping[str, Any], machine: Mapping[str, Any], places: int, alone: bool) -> Dict[str, Any]:
    return {**at_once.key_of(request, machine, {**SETTINGS, "places": places, "also_writes_one_at_a_time": alone}), "version": PROBE}


def _kept(cache: Path, key: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
        saved = lane._load(at_once._place(cache / KEPT, key))
        if saved["key"] == key and saved["found"]["reading"]:
            return dict(saved["found"])
    return None


def kept_holding(cache: Path, model_sha256: Any, here: Callable[[Mapping[str, Any]], bool]) -> Dict[str, Any]:
    """For an estimate: what the newest kept probe of this model file here says of writing with a long context held, or nothing."""
    newest: Dict[str, Any] = {}
    for path in sorted((cache / KEPT).glob("*.json")) if model_sha256 else ():
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            saved = lane._load(path)
            key, found = saved["key"], saved["found"]
            if key["version"] == PROBE and key["model_sha256"] == model_sha256 and here(key["machine"]) and found["holding"] and found["measured"] >= newest.get("measured", ""):
                newest = {**found["holding"], "measured": found["measured"]}
    return newest


def probe(request: Mapping[str, Any], machine: Mapping[str, Any], places: int, alone: bool, cache: Path, say: Callable[[str], None], afresh: bool = False) -> Dict[str, Any]:
    """How prompts are read, and how fast `places` places write with a long context held, or {"not_measured": why}. `alone`: also how fast one at a
    time writes, where no measurement at once has said it. Bounded in time: what does not fit into it is left out."""
    key, began = probe_key(request, machine, places, alone), time.monotonic()
    known = None if afresh else _kept(cache, key)
    if known:
        return {**known, "kept": True}
    problem = at_once.busy()
    if problem:
        return {"not_measured": problem}
    short, long, tokens = SETTINGS["short"], min(SETTINGS["long"], request["server"]["context_tokens"] - 2 * SETTINGS["tokens"]), SETTINGS["tokens"]
    say("measuring how fast prompts of %s and %s tokens are read, and how fast it writes after the long one" % (format(short, ","), format(long, ",")))
    deadline, holding = began + SETTINGS["seconds"], {}  # type: ignore[var-annotated]
    try:
        with at_once.own_server(request, cache, deadline) as (server, stop):
            def left() -> float:
                if stop.reason:
                    raise lane.HarnessError("interrupted while the server was measured")
                if time.monotonic() > deadline:
                    raise lane.HarnessError("the server was too slow to be measured in %d s" % SETTINGS["seconds"])
                return deadline - time.monotonic()

            with server(places) as base:
                try:
                    material = lane._http_json(base + "/tokenize", {"content": "\n\n".join(at_once.PROMPTS)}, timeout=left())["tokens"]

                    def text_of(start: int, length: int) -> List[int]:
                        """So many tokens of the neutral prompts, one after another and again, from another place in them for each `start`."""
                        return [material[(37 * start + at) % len(material)] for at in range(length)]

                    build = lane.observe_server(base, request, None)["build"]
                    _asks(base, request, 0, text_of(99, 64), 16, left())  # thrown away: the engine builds its code for it then
                    shorts = [_asks(base, request, 0, text_of(turn, short), tokens if alone else 1, left()) for turn in range(SETTINGS["rounds"])]
                    started, filled = time.monotonic(), [text_of(50 + place, long) for place in range(places)]
                    longs = [_asks(base, request, 0, filled[0], 1, left())]
                    each = time.monotonic() - started
                    goes_on = [[*held, *text_of(80 + place, 1)] for place, held in enumerate(filled)]
                    one = _together(base, request, goes_on[:1], tokens, left())
                    if one:
                        holding = {"context_tokens": long, "one_at_a_time": round(one, 1), "at_once": places, "together": round(one, 1) if places == 1 else None}
                    if one and places > 1 and places * each < left() / 2:
                        longs += [_asks(base, request, place, filled[place], 1, left()) for place in range(places)]  # the first one too: it wrote meanwhile
                        several = _together(base, request, goes_on, tokens, left())
                        holding["together"] = several and round(several, 1)
                except (OSError, lane.HarnessError):
                    left()  # a stop, or the time that is over, is why
                    raise
                left()
    except lane.HarnessError as error:
        if str(error).startswith("interrupted"):
            raise
        return {"not_measured": str(error).replace("; see private/server.log", "")}
    except RuntimeError as error:  # the lane's lock
        return {"not_measured": str(error)}
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, urllib.error.URLError) as error:
        return {"not_measured": "the measurement could not be made (%s)" % type(error).__name__}

    def reading(length: int, made: Sequence[Mapping[str, float]]) -> Dict[str, Any]:
        whole = [one_ for one_ in made if one_["prompt_n"] >= length - 1 and one_["prompt_ms"] > 0]  # not one that the server answered from what it held
        return {"prompt_tokens": length, "tokens_per_second": round(statistics.median(1000 * one_["prompt_n"] / one_["prompt_ms"] for one_ in whole), 1),
                "first_token_seconds": round(statistics.median(one_["prompt_ms"] for one_ in whole) / 1000, 3), "readings": len(whole)} if whole else {}
    found = {"build": build, "reading": [one_ for one_ in (reading(short, shorts), reading(long, longs)) if one_], "holding": holding or None,
             "one_at_a_time": round(statistics.median(1000 * one_["predicted_n"] / one_["predicted_ms"] for one_ in shorts), 1) if alone and all(one_["predicted_ms"] > 0 for one_ in shorts) else None,
             "seconds": round(time.monotonic() - began, 1), "measured": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not found["reading"]:
        return {"not_measured": "the server gave no usable timings"}
    with contextlib.suppress(OSError):  # a result that cannot be kept is still a result
        (cache / KEPT).mkdir(exist_ok=True, mode=0o700)
        write_json_atomic(str(at_once._place(cache / KEPT, key)), {"key": key, "found": found})
    return {**found, "kept": False}


# The report ----------------------------------------------------------------------------------------

def report_of(model: Mapping[str, Any], machine: Mapping[str, Any], request: Mapping[str, Any], runtime: str, chosen: Mapping[str, Any], probed: Mapping[str, Any]) -> Dict[str, Any]:
    """The report's data. `chosen` is what the measurement at once gave, `probed` what `probe` did. Either can be {"not_measured": why}."""
    best = chosen.get("used")
    tried = {one["at_once"]: one["tokens_per_second"] for one in chosen["tried"]} if best else {}
    # Everything that makes two of these reports comparable, and nothing that was measured: another report can name a setup by the digest of it.
    setup = {"engine": {"name": ENGINE, "build": probed.get("build"), "runtime": runtime, "sha256": request["server"]["binary_sha256"],
                        "libraries_sha256": lane._libraries_digest(Path(request["server"]["binary"]))}, "model": dict(model),
             "sampler": lane.sampler(request), "sampled_on_card": card_sampling.asked(request),  # asked for: whether a server did that is in its log
             "context_tokens": request["server"]["context_tokens"], "kv_cache": dict(request["server"].get(kv_cache.FIELD) or {"k": "f16", "v": "f16"}), "gpu_layers": request["server"]["gpu_layers"]}
    return {
        "version": VERSION, "experimental": True, "what": WHAT, "thinking": dict(THINKING), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": dict(machine),
        "setups": [{
            "setup_sha256": lane._digest({**setup, "engine": {**setup["engine"], "build": None}, "model": model["sha256"], "sampler": {name: float(value) if isinstance(value, (int, float)) else value for name, value in setup["sampler"].items()}}), **setup,
            "writing": {"one_at_a_time": tried.get(1) or probed.get("one_at_a_time"),
                        "best": {"at_once": best, "tokens_per_second": tried[best], "each": round(tried[best] / best, 1), "words": chosen["words"],
                                 "most_that_memory_held": best == chosen["ceiling"] and best < MOST} if best else None,
                        "tried": list(chosen.get("tried") or []), "measured": chosen.get("measured"), "not_measured": chosen.get("not_measured")},
            "reading": {"clock": "server", "prompts": list(probed.get("reading") or []), "measured": probed.get("measured"), "not_measured": probed.get("not_measured")},
            "holding": probed.get("holding")}]}


def _number(value: float) -> str:
    return format(round(value), ",") if value >= 10 else "%.1f" % value


def _seconds(value: float) -> str:
    return "%.0f ms" % (1000 * value) if value < 1 else "%.1f s" % value


def _rows(report: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """The figures, a label and a short text each: the same in the text report and on the page."""
    setup, rows = report["setups"][0], []
    writing, prompts, holding = setup["writing"], setup["reading"]["prompts"], setup["holding"]
    best = writing["best"]
    if writing["one_at_a_time"]:
        rows.append(("One at a time", "%s tokens a second" % _number(writing["one_at_a_time"])))
    rows.append(("Best at once", "not measured: %s" % writing["not_measured"] if not best else "1: more at once was not faster" if best["at_once"] == 1 else
                 "%d: %s tokens a second together, %s each%s" % (best["at_once"], _number(best["tokens_per_second"]), _number(best["each"]), ". Memory held no more" if best["most_that_memory_held"] else "")))
    if prompts:
        rows.append(("First token", "after %s, by the server's clock" % ", ".join("%s for a prompt of %s tokens" % (_seconds(one["first_token_seconds"]), format(one["prompt_tokens"], ",")) for one in prompts)))
        rows.append(("Reads prompts", "at %s tokens a second" % " and ".join(_number(one["tokens_per_second"]) for one in prompts)))
    else:
        rows.append(("First token", "not measured: %s" % setup["reading"]["not_measured"]))
    if holding:
        rows.append(("Long context", "with %s tokens held: %s tokens a second%s" % (
            format(holding["context_tokens"], ","), _number(holding["one_at_a_time"]), ", or %s at %d at once" % (_number(holding["together"]), holding["at_once"]) if holding["together"] and holding["at_once"] > 1 else "")))
    if best and len(writing["tried"]) > 1:
        rows.append(("Tried", "%s. %s" % (", ".join("%s at %d" % (_number(one["tokens_per_second"]), one["at_once"]) for one in writing["tried"]), best["words"])))
    return rows


def sampler_words(sampler: Mapping[str, Any]) -> str:
    """The settings that do something, as a person reads them. Whatever is off is in the JSON."""
    off = {**lane.NEUTRAL, **lane.OPEN}
    return ", ".join("%s %s" % (name.replace("_", " "), value) for name, value in sorted(sampler.items(), key=lambda one: (one[0] != "temperature", one[0])) if name != "samplers" and off.get(name) != value)


def _setup_rows(report: Mapping[str, Any]) -> List[Tuple[str, str]]:
    setup, machine = report["setups"][0], report["machine"]
    model = setup["model"]
    engine, memory, cache = setup["engine"], machine.get("memory_bytes"), setup["kv_cache"]
    return [("Machine", ", ".join(filter(None, (html.machine_of(machine), "%.0f GB" % (memory / 2**30) if memory else None, machine.get("os") or machine.get("system"))))),
            ("Engine", "%s %s, %s tokens of context each, KV cache %s" % (engine["name"], engine["build"] or engine["runtime"], format(setup["context_tokens"], ","),
                                                                          cache["k"] if cache["k"] == cache["v"] else "%s and %s" % (cache["k"], cache["v"]))),
            ("Sampler", "%s, %s" % (sampler_words(setup["sampler"]), "asked for on the graphics card" if setup["sampled_on_card"] else "on the processor")),
            ("Thinking", report["thinking"]["words"]),
            ("Model file", "%s, sha256 %s..." % (model.get("file") or model["label"], model["sha256"][:16]))]


def text(report: Mapping[str, Any]) -> str:
    return "\n".join(["Speed of %s on %s" % (report["setups"][0]["model"]["label"], html.machine_of(report["machine"])), "", *("%-14s %s" % row for row in _rows(report)), "",
                      *("%-14s %s" % row for row in _setup_rows(report)), "", "Experimental. %s" % report["what"], ""])


def page(report: Mapping[str, Any]) -> str:
    setup, label = report["setups"][0], report["setups"][0]["model"]["label"]
    alone, best, prompts = setup["writing"]["one_at_a_time"], setup["writing"]["best"], setup["reading"]["prompts"]
    tiles = [("One at a time", _number(alone), "tokens a second")] if alone else []
    if best:
        tiles.append(("Best together", _number(best["tokens_per_second"]), "tokens a second, %d at once" % best["at_once"]))
    if prompts:
        tiles += [("First token", _seconds(prompts[0]["first_token_seconds"]), "for a prompt of %s tokens" % format(prompts[0]["prompt_tokens"], ",")),
                  ("Reads prompts", _number(prompts[-1]["tokens_per_second"]), "tokens a second, %s long" % format(prompts[-1]["prompt_tokens"], ","))]

    def table(rows: Sequence[Tuple[str, str]]) -> str:
        return '<table class="setup"><tbody>%s</tbody></table>' % "".join("<tr><th>%s</th><td>%s</td></tr>" % (escape(name), escape(words)) for name, words in rows)
    return "\n".join([
        html.head("Speed: %s" % label, "InferGrade speed · experimental", label, "%s · %s" % (html.machine_of(report["machine"]), html.day(report["written"]))),
        '<section class="card"><div class="ci-tiles" style="margin-top:0;grid-template-columns:repeat(auto-fit,minmax(130px,1fr))">%s</div><p class="note said">%s</p></section>' % ("".join(
            '<div class="ci-tile"><p class="ci-label">%s</p><p class="ci-tile-value">%s</p><p class="meta">%s</p></div>' % (escape(name), escape(value), escape(under)) for name, value, under in tiles), escape(report["what"])),
        '<section class="card"><h2>All figures</h2>%s</section>' % table(_rows(report)),
        html.closed("Setup", table(_setup_rows(report)), "machine, engine, sampler, model file"),
        html.how_to_read(["Every figure is the server's own timing, of neutral prompts that belong to no benchmark. Nothing that was written was read or graded",
                          "Together: the speeds of all requests added up, each with a text of its own",
                          "First token: by the server's clock, from the moment it takes the request, with none waiting before it",
                          "This page stays on this machine"]), html.TAIL])


def write(folder: Path, report: Mapping[str, Any], whole: Callable[[Path, str], None]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(folder / (REPORT + ".json")), report)
    whole(folder / (REPORT + ".txt"), text(report))
    whole(folder / (REPORT + ".html"), page(report))


def command(args: Any, index: Any) -> int:
    """`speed`: measures what is not kept yet, and writes the report."""
    def say(line: str) -> None:
        print(line, flush=True)

    kind, model = index.accelerator(), index.load_model(args.model, args.sampler, args.sampler_source, args.label)
    output = Path(args.output or "index-runs/%s-speed" % model["label"]).resolve()
    files, cache = Path(args.files).resolve() if args.files else output.parent / "files", lane.default_cache()
    files.mkdir(parents=True, exist_ok=True)
    with index.file_lock(files / ".fetch.lock", blocking=True):
        found = index.server_files(files, kind, args.server_binary, say)
        found["model"], found["model_sha256"] = index.model_file(model, files, say)
    cards, machine = index.card_list(args.cards or model["cards"]) if kind == "cuda" else None, index.machine(kind)
    # The setup of an ordinary run's first benchmark with its last reply limit, so that a run and this report share one measurement.
    tier = index.definition.first_tier(index.DEFINITION)
    first = next(name for name in index.TIERS[tier] if not index.COMPONENTS[name].get("one_at_a_time") and not index.COMPONENTS[name].get("agent"))
    request = index.request_for(first, index.TIERS[tier][first], model, found, kind, 1, 1, index.definition.ladder(index.DEFINITION, first, tier)[-1], 1.0,
                                on_card=index.asks_for_the_card(first, index.TIERS[tier][first], tier, kind, model))

    def measure() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        chosen = {} if args.measure_again else at_once.as_kept(request, machine, cache)
        probed = _kept(cache, probe_key(request, machine, chosen["used"], False)) if chosen else None
        if probed:
            return chosen, probed
        memory: List[Optional[Dict[str, float]]] = []
        stopped = index.look_at_memory(memory, request, cards, say, cache, False)
        if stopped:
            if stopped.get("outcome") == "interrupted":
                raise KeyboardInterrupt
            return chosen or {"not_measured": stopped["problem"]}, {"not_measured": stopped["problem"]}
        context, escalate = request["server"]["context_tokens"], index.escalate
        fits, why = escalate.first_slots(MOST, 1, context, memory[0], escalate.free_gpu_mib()) if kind == "cuda" else escalate.mac_slots(MOST, context, memory[0])
        index.say_what_closing_would_do(fits, why, say, [], "")
        now = at_once.measured(request, fits, machine, cache, say, afresh=args.measure_again) if fits > 1 else {
            "not_measured": "how many fit in memory is not known here" if why["because"] == escalate.NO_FIGURES else "memory holds one at a time now"}
        # With less memory than at an earlier measurement that one is still this setup's. Only a server with fewer places can be started now.
        chosen = now if now.get("used", 0) >= chosen.get("used", 1) else chosen or now
        return chosen, probe(request, machine, min(fits, chosen.get("used", 1)), "used" not in chosen, cache, say, args.measure_again)

    try:
        chosen, probed = index.packet.on_gpus(cards, measure)
    except lane.HarnessError as error:
        if str(error).startswith("interrupted"):
            raise KeyboardInterrupt from None
        raise
    if "used" not in chosen and "not_measured" in probed:
        raise index.IndexError_("nothing could be measured: %s" % probed["not_measured"])
    shown = {"label": model["label"], "file": Path(found["model"]).name, "sha256": found["model_sha256"], "bytes": Path(found["model"]).stat().st_size}
    report = report_of(shown, machine, request, found["runtime"], chosen, probed)
    write(output, report, index.write_text_whole)
    say("")
    say(text(report))
    say("Written to %s" % output)
    return 0


# In an index run's report --------------------------------------------------------------------------

def tokens_of(row: Mapping[str, Any]) -> int:
    """Every token that a row's benchmark wrote, on every reply limit."""
    return (row.get("escalation") or {}).get("output_tokens") or row.get("output_tokens") or 0


def _measurement(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return (row.get("at_once_chosen") or {}).get("measurement") or {}


def of_run(summary: Mapping[str, Any], specs: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """A run's own speed over its hours, beside the short measurement before it where there was one. None without a finished benchmark, or on
    several machines. Conversations are left out: a second model writes in their time."""
    if summary["setup"].get("machines"):
        return None
    rows = [one for one in summary["components"] if one.get("state") == "complete" and tokens_of(one) and not specs[one["component"]].get("conversations")]
    told = summary.get(queue.FIELD) or {}
    alone = [one for one in rows if one.get("wall_seconds")]
    shared = [one for one in rows if one.get(queue.FIELD)] if (told.get("whole") or {}).get("seconds") else []
    tokens = sum(map(tokens_of, alone)) + (told["whole"]["output_tokens"] if shared else 0)
    seconds = math.fsum(one["wall_seconds"] for one in alone) + (told["whole"]["seconds"] if shared else 0)
    if not tokens or not seconds:
        return None
    run: Dict[str, Any] = {"tokens_per_second": round(tokens / seconds, 1), "output_tokens": tokens, "seconds": round(seconds, 1), "at_once": sorted({one["slots"] for one in alone + shared if one.get("slots")}),
                           # Known of one queue alone: there one log holds every question.
                           "all_places_busy": round(told["full"]["seconds"] / told["whole"]["seconds"], 3) if shared and not alone else None, "thinking": HOW.get(summary["setup"].get("protocol")), "machine_shared": bool(summary["setup"].get("shared_machine"))}
    before, why_not = None, next(filter(None, (_measurement(one).get("not_measured") for one in rows)), None)
    measured = next((one for one in map(_measurement, rows) if one.get("tried") and "not_measured" not in one), None)
    if measured:
        tried = {one["at_once"]: one["tokens_per_second"] for one in measured["tried"]}
        before = {"one_at_a_time": tried.get(1), "several": [{"at_once": count, "tokens_per_second": tried[count]} for count in run["at_once"] if count > 1 and count in tried]}
    found = {"what": "Of this setup, and no part of the index.", "run": run, "before": before, "not_measured": None if before else why_not}
    return {**found, "words": _run_words(found)}


def _run_words(found: Mapping[str, Any]) -> List[str]:
    run, before = found["run"], found["before"]
    numbers = run["at_once"]
    how = "" if not numbers else ", one at a time" if numbers == [1] else ", %s at once" % (numbers[0] if len(numbers) == 1 else "%d to %d" % (numbers[0], numbers[-1]))
    words = ["Over the run: %s tokens a second%s%s (%s tokens in %s)%s%s" % (
        _number(run["tokens_per_second"]), how, ", thinking %s" % run["thinking"] if run["thinking"] else "", format(run["output_tokens"], ","), html._time(run["seconds"]),
        ". All places were busy %d%% of the time" % round(100 * run["all_places_busy"]) if run["all_places_busy"] is not None else "", ". Rough: the machine was shared" if run["machine_shared"] else "")]
    if before:
        said = ["%s one at a time" % _number(before["one_at_a_time"])] if before["one_at_a_time"] else []
        words.append("In short bursts before it: %s" % ", ".join(said + ["%s at %d at once" % (_number(one["tokens_per_second"]), one["at_once"]) for one in before["several"]]))
    else:
        words.append("No short measurement before it%s" % (": %s" % found["not_measured"] if found["not_measured"] else ""))
    return words


def run_lines(found: Optional[Mapping[str, Any]]) -> List[str]:
    return ["", "SPEED     %s" % found["what"], *("          %s" % words for words in found["words"])] if found else []

