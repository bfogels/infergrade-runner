"""Escalating reply limits for the public benchmark lane.

A fixed reply limit cuts different models off at different rates. The rule here is the same for every model: ask every item
at a first limit; ask only the items whose reply ran out again, with the limit multiplied by a factor; repeat up to a
ceiling. An item whose reply has still not ended at the ceiling keeps that reply, which the harness grades as it is, and
the report says how many there are.

Each rung is an ordinary run of the lane in a folder of its own, `rungs/<limit>/`, over the items that it asks: the same
unmodified harness, the same checks, its own server with the context that its limit needs. So a rung can be stopped and
continued like any run, and its saved replies can be graded again. This module only decides what the next rung asks and
how many of its items at once, adds the rungs up, and says what a re-ask was. It writes no prompt, reads no answer and
grades nothing.

The limits are the first one times a factor, up to a ceiling, or a list that the request names (`escalation.limits`),
which can leave a step out. How many at once: a run that asks one at a time does so on every rung. A run that asks
several at once on a server that Runner starts asks a re-ask's rung with as many as the cards hold beside the model
at that rung's larger context, and never more than the first rung: worked out from what the first rung's server logged
about its own memory and what the cards have free, and one fewer each time the server cannot load. Each rung's
identity and the report say how many, and why.

What a re-ask is. llama-server draws a reply from the request's seed and sampler, and the reply limit is not part of
what is drawn. Asked one at a time on a server that Runner started, a re-ask with more room is therefore the same reply,
continued. With several at once, or on a server that somebody else started, the numbers behind a reply depend on what
else the server is doing, so a re-ask is another draw. A report says `continued` only where the setup makes it so and
every re-asked reply was read and begins with the reply that ran out. Anything else is `asked_again`.

See "Escalating reply limits" in runtime/public_harness/README.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from infergrade import public_harness as lane
from infergrade import public_harness_bfcl as bfcl
from infergrade import public_harness_card_sampling as card_sampling
from infergrade import public_harness_evidence as evidence
from infergrade import public_harness_inspect as inspect_log
from infergrade import public_harness_livecodebench as lcb
from infergrade import public_harness_sandbox as sandbox
from infergrade.atomic_json import write_json_atomic

FIELD = lane.ESCALATION
# One reply for each item, so a reply that ran out can be asked again alone. LiveCodeBench's reply is the program, and each
# rung's own grading pass tests what that rung holds.
ESCALATES = ("gpqa_diamond", "mmlu_pro", "bbeh_mini", "ifbench", "openai_mrcr", bfcl.SINGLE_TURN, lcb.BENCHMARK)
MANY_REPLIES = ("one item of this benchmark is many replies. The unmodified harness applies the limit to each of them and goes on with the conversation, "
                "so a single reply that ran out cannot be asked again with more room. The run keeps the fixed limit")
NOT_AMONG = "this benchmark is not among those that are asked with escalating limits. The run keeps the fixed limit"
CONTINUED, ASKED_AGAIN, NONE = "continued", "asked_again", "none"
WHY = {CONTINUED: "Runner started this llama-server and every rung asked one item at a time with the same seed and sampler, so a re-ask with more room draws the same reply and goes on with it",
       "several_at_once": "the first rung asked several items at once. What a server computes for one reply then depends on the others beside it, so a re-ask is another draw",
       "attached": "Runner did not start this server and cannot know what else it was doing or whether it honours the seed, so a re-ask counts as another draw"}
# What a run's budgets are, which may be raised when a run is continued. Everything else in its settings has to stay.
BUDGETS = ("wall_seconds", "total_output_tokens")
# A reply that ran out can end in the middle of a character or of a tag that the server holds back. This many characters at its end are not compared.
SLACK = 16
RUNGS = "rungs"
AS_BEGUN = "as_this_run_began"  # the number that it has asked an earlier benchmark with, at the same context
NO_ROOM = "the server exited while loading the model"  # the lane's words when a server ends before it is ready: most often its context does not fit
# Of the cards' free memory, this share and this much are left alone: the server's own figures are of its large buffers only.
MARGIN_SHARE, MARGIN_MIB = 0.03, 512
AS_ASKED, BY_MEMORY, COULD_NOT_LOAD = "as_the_first_rung", "memory_estimate", "the_server_could_not_load_more"
THE_MOST, NO_FIGURES = "the_most_allowed", "no_memory_figures"  # for a first asking whose number the memory decides
# What decided a number, as the setup says it, and beside a Mac's own figures the row and the rung too.
BY_THE_CARDS, BY_THIS_MAC = "the_cards_free_memory", "this_macs_free_memory"
# On a Mac the model shares one memory with everything else. This much of it is never counted as free, whichever is more: it is for macOS, the
# programs in use, the benchmark tools and what the server keeps outside its large buffers, such as its copies of the prompts' caches.
MAC_KEPT_SHARE, MAC_KEPT_MIB = 1 / 8, 2048
MAC_SETTLES_SECONDS = 2.0  # macOS takes about this long to count a stopped server's memory as free again
# One look can fall into a moment in which another program borrows gigabytes: macOS's own on-device model was seen to wire 2 GB for 5 to 30 seconds,
# about once a minute. So the figure is the middle of many looks. PROVISIONAL: longer than such a moment, and short against a run of hours.
MAC_LOOKS, MAC_LOOK_SECONDS = 45, 1.0
BEFORE_THE_LOAD, AFTER_THE_LOAD = "before_the_load", "after_the_load"  # which looks decided
_KV = re.compile(rb"llama_kv_cache: size = +([\d.]+) MiB \( *(\d+) cells, +\d+ layers, +\d+/(\d+) seqs\)")
_BUFFER = re.compile(rb"(\w+) (?:model|compute) buffer size = +([\d.]+) MiB")
# "- MTL0    : Apple M1 Pro (12124 MiB, 12123 MiB free)": the first figure is the working set that Metal recommends for this Mac. The second
# leaves out only what this server itself holds, so it says nothing of what other programs use.
_METAL = re.compile(rb"- MTL\d+ *: [^\n]*\((\d+) MiB, \d+ MiB free\)")


def escalates(panel: Mapping[str, Any]) -> bool:
    return panel["benchmark"] in ESCALATES


def why_fixed(panel: Mapping[str, Any]) -> str:
    return MANY_REPLIES if panel["benchmark"] in lane.MANY_REPLIES else NOT_AMONG


def limits_of(request: Mapping[str, Any]) -> List[int]:
    """The reply limit of each rung: the first, times the factor each time, and the ceiling itself as the last."""
    limit, asked, found = request["limits"]["output_tokens_per_item"], request[FIELD], []
    if isinstance(asked.get("ladder", asked.get("limits")), list) and asked.get("escalates", True):  # named one by one, in a request or in a run's identity
        return list(asked.get("ladder", asked["limits"]))
    while limit < asked["ceiling_tokens"]:
        found.append(limit)
        limit *= asked.get("factor", 2)
    return found + [asked["ceiling_tokens"]]


def named(request: Mapping[str, Any], panel: Mapping[str, Any]) -> Dict[str, Any]:
    """What a run's identity says about its reply limits."""
    first, asked = request["limits"]["output_tokens_per_item"], request[FIELD]
    # `ladder` only where the request named its limits one by one: then there is no factor, and every other run keeps its exact fields.
    return {"first_tokens": first, "factor": None if "limits" in asked else asked.get("factor", 2), "ceiling_tokens": asked["ceiling_tokens"],
            "limits": limits_of(request) if escalates(panel) else [first], "escalates": escalates(panel),
            **({"ladder": list(asked["limits"])} if "limits" in asked else {})}


def fixed(identity: Mapping[str, Any]) -> Dict[str, Any]:
    """For the report of a run that was asked to escalate on a benchmark that cannot: that it kept one limit, and why."""
    return {"escalates": False, "limits": [identity["limits"]["output_tokens_per_item"]], "why": why_fixed(lane.load_panel(identity["panel_id"]))}


def expected(request: Mapping[str, Any]) -> Tuple[str, str]:
    """(what a re-ask is in this setup, why). `request` can be a run's identity."""
    if request["server"]["mode"] != "managed":
        return ASKED_AGAIN, WHY["attached"]
    if request.get("concurrency", 1) > 1:
        return ASKED_AGAIN, WHY["several_at_once"]
    return CONTINUED, WHY[CONTINUED]


# One rung ------------------------------------------------------------------------------------

def _narrowed(whole: Mapping[str, Any], asks: List[Any]) -> Dict[str, Any]:
    """The panel of the items that a rung asks, in the panel's order. Without the digest of their rows."""
    places = {item: place for place, item in enumerate(whole["item_ids"])}
    if len(set(asks)) != len(asks) or not asks or any(item not in places for item in asks) or [places[item] for item in asks] != sorted(places[item] for item in asks):
        raise lane.HarnessError("a rung asks items that are not the panel's, or not in its order")
    return {name: [value[places[item]] for item in asks] if name in lane.PER_ITEM else value for name, value in whole.items()}


def part(home: Path, whole: Mapping[str, Any], asks: List[Any]) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """(the panel of the items that a rung asks, their rows where the lane writes the harness's dataset).

    The rows are read with the whole panel, which checks them against its pin. The part's own digest is then worked out from
    those rows, so that every later check of "the panel's rows" holds for the part as it does for a whole panel.
    """
    panel = _narrowed(whole, asks)
    if whole["harness"] != "evalscope":
        return panel, None
    rows = lane.read_rows(home, whole)
    if asks == whole["item_ids"]:
        return panel, rows
    chosen = [rows[whole["item_ids"].index(item)] for item in asks]
    if lcb.applies(whole):  # its rows stay in the harness's environment, and so does their digest
        key, source = lane._ROW_ID[whole["benchmark"]], home / "scorers" / whole["benchmark"] / whole["dataset"]["file"]
        done = subprocess.run([str(home / "venv/bin/python"), "-I", "-c", lcb.ROWS, str(source), key, json.dumps(asks)], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)
        found = done.stdout.split()
        if done.returncode or len(found) != 2 or int(found[0]) != whole["dataset"]["rows"]:
            raise lane.HarnessError("the panel's data could not be read")
        panel["rows_sha256"] = found[1]
    else:
        panel["rows_sha256"] = hashlib.sha256("".join(map(lane._canonical_row, chosen)).encode()).hexdigest()
    return panel, chosen


def rung_request(request: Mapping[str, Any], limit: int, place: int, at_once: int = 1) -> Dict[str, Any]:
    """The lane's request for one rung: this limit, the context that each item needs with it, and after the first rung `at_once` items at a time.

    Its budgets are the lane's largest: the whole run's budget is handed to each rung as what is left of it, so that
    continuing with a larger budget does not make a rung another run.
    """
    first = request["limits"]["output_tokens_per_item"]
    rung = {name: value for name, value in request.items() if name != FIELD and (name != "concurrency" or not place)}
    rung["limits"] = {**request["limits"], "output_tokens_per_item": limit, **{name: lane.LIMITS[name][1] for name in BUDGETS}}
    if place and at_once > 1:
        rung["concurrency"] = at_once
    if request["server"]["mode"] == "managed" and place:
        # As much more context as the limit is larger. llama-server rounds a slot's context up to a multiple of 256, and the lane
        # wants the exact figure confirmed, so a ceiling that is no such multiple is rounded up here.
        rung["server"] = {**request["server"], "context_tokens": -(-(request["server"]["context_tokens"] + limit - first) // 256) * 256}
    return rung


# How many at once on a rung after the first ------------------------------------------------------

def memory_seen(log: bytes) -> Optional[Dict[str, float]]:
    """What a llama-server wrote about its own memory while it loaded: megabytes of attention cache for each token of
    one question's context, and the megabytes of its other buffers that are not on the processor (the weights and the compute buffers).
    On a Mac also the working set that Metal recommends, and the megabytes of the buffers on the processor, which there are in the same memory.
    None where the log names no cache."""
    log = lane.kv_cache.load_part(log)  # what it wrote later is not about what it was started with
    # The size is of all streams together and the cells are of one. Each question has a stream of its own, or all share the cells of a single one.
    caches = [(float(size) / max(1, int(streams)), int(cells)) for size, cells, streams in _KV.findall(log)]
    if not caches or not max(cells for _, cells in caches):
        return None
    # A second, short cache for layers that look at a window is counted with the first: a little too much, never too little.
    buffers, metal = [(device.upper().startswith(b"CPU"), float(size)) for device, size in _BUFFER.findall(log)], _METAL.search(log)
    return {"cache_mib_per_token": math.fsum(size for size, _ in caches) / max(cells for _, cells in caches),
            "other_mib": round(math.fsum(size for on_processor, size in buffers if not on_processor), 2),
            **({"working_set_mib": float(metal.group(1)), "processor_mib": round(math.fsum(size for on_processor, size in buffers if on_processor), 2)} if metal else {})}


def free_gpu_mib() -> Optional[float]:
    """Megabytes that the NVIDIA cards of this run have free now, together. None where nvidia-smi says nothing: another kind of machine."""
    rows = [line.split(",") for line in lane._output("nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits").splitlines() if line.strip()]
    chosen = [name.strip() for name in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if name.strip()]
    try:
        free = [float(total) - float(used) for index, total, used in rows if not chosen or index.strip() in chosen]
    except ValueError:
        return None
    return math.fsum(free) if free else None


def kept_mac_mib() -> Optional[float]:
    """Megabytes of this Mac's memory that are left to everything else, whatever is free (MAC_KEPT_SHARE, MAC_KEPT_MIB). None where macOS does not say how much it has."""
    total = lane._output("sysctl", "-n", "hw.memsize").strip()
    return max(MAC_KEPT_MIB, int(total) / 2 ** 20 * MAC_KEPT_SHARE) if total.isdigit() else None


def mac_look() -> Optional[Dict[str, float]]:
    """One look at this Mac's memory, in megabytes: `free`, what macOS can give without compressing or swapping anything, less what is kept for everything
    else, which can be below 0; and `others`, what programs hold. None where macOS does not say.

    `free` is the empty pages, the pages of files ("can be evicted and refetched under pressure and do not need to be compressed", `man vm_stat`), and the pages of programs
    that they have marked as not needed: purgeable ("the system may reclaim without preserving contents", `man meminfo`) and reusable ("can be reused (by anyone)",
    sys/mman.h). A process that took 3 GB in steps got all of these kinds, with the pressure level at normal and no swapping. It also got memory that macOS compressed for it. That is not
    counted: whoever it belongs to can want it back in the next moment, and nothing says beforehand who will.
    On Linux this is MemAvailable. `kern.memorystatus_level`, the percentage that `memory_pressure` prints, is another figure: everything that is neither wired nor compressed
    already, also what programs are using. The pressure level says only that memory is short now."""
    pages, kept = lane._output("vm_stat"), kept_mac_mib()
    size = re.search(r"page size of (\d+) bytes", pages)
    found = {name: int(count) for name, count in re.findall(r"^(Pages free|Pages purgeable|File-backed pages|Anonymous pages|Pages occupied by compressor): +(\d+)", pages, re.M)}
    if not size or kept is None or not {"Pages free", "File-backed pages"} <= set(found):
        return None
    reusable = lane._output("sysctl", "-n", "vm.page_reusable_count").strip()
    unneeded = found.get("Pages purgeable", 0) + (int(reusable) if reusable.isdigit() else 0)
    each = int(size.group(1)) / 2 ** 20
    return {"free": (found["Pages free"] + found["File-backed pages"] + unneeded) * each - kept,
            "others": max(0.0, (found.get("Anonymous pages", 0) + found.get("Pages occupied by compressor", 0) - unneeded) * each)}


def falling(looks: List[float]) -> bool:
    """Whether what is free goes down all the time: every look of the last third is below every one of the first, and the middle third lies between them.
    So it is while programs take back what a load of ours, or a server that just ended, had pushed out of memory. A moment's dip at the end is not that."""
    third = len(looks) // 3
    if not third:  # too few to tell
        return False
    first, between, last = looks[:third], statistics.median(looks[third:-third]), looks[-third:]
    return max(last) < min(first) and statistics.median(last) < between < statistics.median(first)


def mac_memory(enough: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """`mib`: what can be used, from MAC_LOOKS looks, with the `looks`, the `lowest`, `middle` and `highest` of them, the `seconds` they took, and what `others` hold.

    The middle look, because a moment in which another program borrows memory is what the part that is kept for everything else is there for, and one look at such a
    moment would take it off twice. But never more than:

    - the lowest look and that kept part together: then the model still fits when such a moment comes again;
    - the lowest look, where they are `falling`;
    - the lowest of the last three, where all three are below the middle one. A drop that is not over has not been shown to be a moment. So up to MAC_LOOKS more looks are
      taken until it is over, and if it is not by then it counts.

    `enough`: a figure from earlier looks, which stands (`stands`) where the first three find as much and do not fall. As soon as one is lower every look is taken. None where macOS does not say."""
    began, looks, last = time.monotonic(), [], None  # type: ignore[var-annotated]

    def unfinished() -> bool:
        return max(looks[-3:]) < statistics.median(looks)

    while len(looks) < MAC_LOOKS or len(looks) < 2 * MAC_LOOKS and unfinished() and not falling(looks):
        if looks:
            time.sleep(MAC_LOOK_SECONDS)
        last = mac_look()
        if last is None:
            return None
        looks.append(last["free"])
        if len(looks) == 3 and enough is not None and min(looks) >= enough and not falling(looks):
            break
    middle = statistics.median(looks)
    stands = len(looks) == 3 < MAC_LOOKS
    return {"mib": min(looks) if falling(looks) else min(middle, min(looks) + (kept_mac_mib() or 0.0), min(looks[-3:]) if unfinished() else math.inf), "lowest": min(looks), "middle": middle,
            "highest": max(looks), "seconds": round(time.monotonic() - began, 1), "looks": [round(look) for look in looks], "others": last["others"] if last else 0.0, "stands": stands}


def settled_mac_memory(before: Mapping[str, Any], after: Mapping[str, Any]) -> Tuple[Mapping[str, Any], float, str]:
    """(the looks that decide, what can be used, "before_the_load" or "after_the_load"), from the looks before the model was loaded once and after.

    A load shows what macOS gives back only when something large asks. But it also pushes other programs out, and what they lost looks free until they want it back. So the
    looks after it count for more only where every one of them is above the figure from before, and they do not fall: then in all that time nobody wanted it back. And of
    them the lowest counts. Unless even that is above every look before, a moment as bad as the worst one before has to fit as well, with the part kept for everything else used up.
    Where they are lower the lower figure counts, and otherwise the one from before."""
    if after["lowest"] > before["mib"] and not falling(after["looks"]):
        worst = math.inf if after["lowest"] > before["highest"] else before["lowest"] + (kept_mac_mib() or 0.0)
        if min(after["lowest"], worst) > before["mib"]:
            return after, min(after["lowest"], worst), AFTER_THE_LOAD
    if after["mib"] < before["mib"]:
        return after, after["mib"], AFTER_THE_LOAD
    return before, before["mib"], BEFORE_THE_LOAD


def free_mac_mib(seen: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Megabytes that a model server's Metal buffers may take on this Mac now, by what `memory_of` or `memory_seen` found. The smaller of two:

    - the working set that Metal recommends. More than that is not refused: macOS then moves memory about and the Mac slows down;
    - the memory that can be used without swapping, less the server's buffers on the processor. Never more than `memory_of` settled on.

    None where Metal or macOS does not say: then nothing is guessed."""
    if not seen or not seen.get("working_set_mib"):
        return None
    time.sleep(MAC_SETTLES_SECONDS)
    now = mac_memory(enough=seen.get("settled_mib"))
    if now is None or not all(math.isfinite(one) for one in (now["mib"], seen["working_set_mib"], seen["processor_mib"], seen.get("settled_mib", 0.0))):  # `min` and `max` would pass a NaN over
        return None
    left = seen["settled_mib"] if now["stands"] else min(now["mib"], seen.get("settled_mib", now["mib"]))  # what is lower now always counts
    return max(0.0, min(seen["working_set_mib"], left - seen["processor_mib"]))


def slots_that_fit(wanted: int, context_tokens: int, seen: Optional[Mapping[str, Any]], free_mib: Optional[float]) -> Tuple[int, Dict[str, Any]]:
    """(how many items at once a rung asks, why): as many as the first rung where nothing is known of the memory, and
    otherwise as many contexts of this rung's size as the cards hold beside the model, at least one and at most `wanted`. `memory` has `estimate_exceeded` where
    not even one fits by these figures."""
    if wanted < 2 or not seen or free_mib is None:
        return wanted, {"asked": wanted, "used": wanted, "because": AS_ASKED}
    each = seen["cache_mib_per_token"] * context_tokens
    room = free_mib * (1 - MARGIN_SHARE) - MARGIN_MIB - seen["other_mib"]
    used = max(1, min(wanted, int(room // each) if each > 0 else wanted))
    return used, {"asked": wanted, "used": used, "because": BY_MEMORY if used < wanted else AS_ASKED,
                  "memory": {"free_mib": round(free_mib), "model_and_buffers_mib": round(seen["other_mib"]), "each_mib": round(each), **({"estimate_exceeded": True} if room < each else {})}}


def needed_and_usable(at_once: int, memory: Mapping[str, float]) -> Tuple[float, float]:
    """Gigabytes that so many at once take with the model, and that may be used, from a decision's `memory` (`slots_that_fit`)."""
    return (memory["model_and_buffers_mib"] + at_once * memory["each_mib"]) / 1024, max(0.0, memory["free_mib"] * (1 - MARGIN_SHARE) - MARGIN_MIB) / 1024


def first_slots(most: int, usual: int, context_tokens: int, seen: Optional[Mapping[str, Any]], free_mib: Optional[float]) -> Tuple[int, Dict[str, Any]]:
    """(how many items at once a first asking begins with, why): as `slots_that_fit`, up to `most`. Where nothing is known of the memory, the `usual` number."""
    if not seen or free_mib is None:
        return usual, {"asked": most, "used": usual, "because": NO_FIGURES}
    used, why = slots_that_fit(most, context_tokens, seen, free_mib)
    return used, {**why, "because": BY_MEMORY if used < most else THE_MOST}


def mac_slots(most: int, context_tokens: int, seen: Optional[Mapping[str, Any]]) -> Tuple[int, Dict[str, Any]]:
    """(how many items at once this Mac's memory holds, why): at most `most`, and one where nothing is known. A server on a Mac that takes too much
    does not end while it loads, as on a card. It pushes the machine into swap, so a number that was not worked out is never tried.
    It is a ceiling: how fast a server is with so many is another matter (capability_index_at_once.py)."""
    used, why = first_slots(most, 1, context_tokens, seen, free_mac_mib(seen))
    if "memory" in why and seen:
        why["memory"] = {**why["memory"], "working_set_mib": round(seen["working_set_mib"]), **{"looks_" + name: round(seen["settled_" + name]) for name in ("lowest", "middle", "highest", "seconds") if "settled_" + name in seen},
                         **{name: seen[name] for name in ("decided_by", "looks_before", "looks_after") if name in seen}}
        if "others_mib" in seen:  # what would fit if nothing else held any memory, by the same arithmetic
            closed = max(0.0, min(seen["working_set_mib"], seen["settled_mib"] + seen["others_mib"] - seen["processor_mib"]))
            why["memory"].update(others_hold_mib=round(seen["others_mib"]), fit_with_others_closed=slots_that_fit(most, context_tokens, seen, closed)[0])
    return used, {**why, "used": used, "chosen_by": BY_THIS_MAC}


def memory_of(request: Mapping[str, Any], cache: Path, say: Callable[[str], None], go: Optional[lane.Go] = None) -> Optional[Dict[str, Any]]:
    """`memory_seen` of this request's own server, started once for a single item and stopped again. Asks nothing.
    Without sampling on the card, which takes little memory and which a server may not know: the figures must not depend on it.
    On a Mac with what `settled_mac_memory` made of the looks at its memory before the load and after, and every look.
    None where the server does not load or logs no cache. A stop meanwhile is the lane's own "interrupted" error. `go` is spent on the looks before the load:
    lane.NoRoom where these have no room for it."""
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with lane.file_lock(cache / "benchmark.lock", blocking=False, busy_message="Another public benchmark run is active."), \
            tempfile.TemporaryDirectory(prefix="ig-memory-") as folder:
        log, port = Path(folder) / "server.log", lane._free_port()
        if mac_look() is not None:
            say("looking at the free memory for %d seconds" % (MAC_LOOKS * MAC_LOOK_SECONDS))
        before = mac_memory()
        say("loading the model once to see how much memory a question needs")
        try:
            with lane._Stop() as stop, lane.serving(card_sampling.without(request), port, 1, lane._base_env({"HOME": folder}), log, Path(folder), go=go, reading=before) as process:
                lane._wait_ready("http://127.0.0.1:%d/health" % port, process, stop, time.monotonic() + 600, lambda: None)
        except lane.HarnessError as error:
            if str(error).startswith("interrupted") or isinstance(error, lane.NoRoom):
                raise
            return None
        seen = memory_seen(log.read_bytes())
        if not seen or "working_set_mib" not in seen or before is None:
            return seen
        time.sleep(MAC_SETTLES_SECONDS)
        say("looking at the free memory again, now that the model was loaded once")
        after = mac_memory()  # all of them: a load of ours has just moved everything about
        if after is None:
            return seen
        decides, mib, by = settled_mac_memory(before, after)
        return {**seen, "settled_mib": mib, **{"settled_" + name: decides[name] for name in ("lowest", "middle", "highest", "seconds")}, "decided_by": by, "others_mib": before["others"],
                "looks_before": before["looks"], "looks_after": after["looks"]}


def _first_log(output: Path, limits: List[int]) -> bytes:
    try:
        return (_folder(output, limits[0]) / "private" / "server.log").read_bytes()
    except OSError:
        return b""


def _asked_any(folder: Path) -> bool:
    record = _saved(folder)[1]
    return any(attempt.get("asked") for attempt in (record or {}).get("attempts") or [])


def capped(chosen: Optional[Mapping[str, Any]], at_once: int, go: lane.Go) -> Dict[str, Any]:
    """An `at_once_chosen` whose number the memory gate made smaller at the start. What was chosen before stays beside it."""
    why = go.capped or {}
    return {**(chosen or {"asked": at_once}), **{name: why[name] for name in ("memory", "chosen_by") if name in why}, "used": go.at_once, "because": BY_MEMORY,
            "capped": {"from": at_once, "to": go.at_once, "because": "less_memory_was_free_at_the_start"}}


def ran_out(item: Mapping[str, Any]) -> bool:
    """A reply of the model that reached its limit before it ended. Only such an item is asked again."""
    return bool(item.get("model_reply") and item.get("hit_token_cap"))


def _folder(output: Path, limit: int) -> Path:
    return output / RUNGS / str(limit)


def _saved(folder: Path) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """(a rung's report, its run.json), each None if it is not there or cannot be read."""
    found: List[Optional[Dict[str, Any]]] = []
    for name in ("report.json", "run.json"):
        try:
            value = lane._load(folder / name)
        except (OSError, ValueError):
            value = None
        found.append(value if isinstance(value, dict) else None)
    return found[0], found[1]


def _complete(folder: Path) -> Optional[Dict[str, Any]]:
    """The report of a rung that asked and graded everything it had to, or None."""
    report, record = _saved(folder)
    if report and record and record.get("state") == "complete" and report.get("state") == "complete" and record.get("identity_sha256") == report.get("identity_sha256"):
        return report
    return None


def _spent(output: Path, limits: List[int], but: Optional[int] = None) -> Tuple[float, int]:
    """(wall seconds, output tokens) that the rungs have used, model loading and stopped attempts included. `but` leaves one rung out."""
    seconds, tokens = 0.0, 0
    for limit in limits:
        report, record = _saved(_folder(output, limit))
        if limit == but:
            continue
        seconds += sum(attempt.get("wall_seconds") or 0 for attempt in (record or {}).get("attempts") or [])
        tokens += ((report or {}).get("summary") or {}).get("output_tokens") or 0
    return seconds, tokens


# What the replies of two rungs show ------------------------------------------------------------

def _texts(private: Path, label: str, panel: Mapping[str, Any]) -> Dict[Any, Tuple[str, str]]:
    """Item -> (the reply's text, its thinking) as a rung's own logs hold them. An item that cannot be read is left out, never guessed."""
    try:
        if lcb.applies(panel):  # the harness saw placeholders. The relay kept what the model wrote
            answers = sandbox.kept_answers(private / sandbox.REPLIES, sandbox.recorded_ids(private / sandbox.COLLECT, label, panel))
            kept = {said: sandbox._reply(answer["response"]) for said, answer in answers.items()}
            return {item: (kept[said]["text"], kept[said]["thinking"]) for item, said in zip(panel["item_ids"], panel["sent_sha256"]) if said in kept}
        work = private / "harness"
        if panel["harness"] == "evalscope":
            places, found = lane._places(panel, [{}] * len(panel["item_ids"])), {}
            for path in lane._native_files(work, "predictions", label, panel["benchmark"]):
                for row in lane._jsonl(path):
                    if (path.name, row.get("index")) in places and (row.get("model_output") or {}).get("choices"):
                        found[panel["item_ids"][places[path.name, row["index"]]]] = lane._reply(row)
            return found
        path = inspect_log.latest_log(work)
        log = inspect_log._read(path) if path else {}
        if panel["benchmark"] == bfcl.SINGLE_TURN:
            talks = {sample["id"]: bfcl.exchanges(sample) for sample in bfcl._samples(log)}
            return {item: lane._split(talk[-1]["reply"].get("content") or "") for item, talk in talks.items() if talk and talk[-1]["reply"]}
        return {sample["id"]: lane._split(sample["output"]["choices"][0]["message"].get("content") or "") for sample in inspect_log._finished(log)}
    except (OSError, ValueError, LookupError, TypeError, AttributeError, lane.HarnessError):
        return {}


def continues(earlier: Tuple[str, str], later: Tuple[str, str]) -> bool:
    """Whether a reply begins with the reply that ran out before it: the same thinking and text, as far as the earlier one got.

    The last characters of the earlier reply are not compared, and it has to hold more than those: an empty reply shows nothing.
    """
    (text, thinking), (more_text, more_thinking) = ((part.strip() for part in reply) for reply in (earlier, later))
    if text:  # it had finished thinking and begun its answer
        return more_thinking == thinking and len(text) > SLACK and more_text.startswith(text[:-SLACK])
    return len(thinking) > SLACK and more_thinking.startswith(thinking[:-SLACK])


# Adding the rungs up ---------------------------------------------------------------------------

def assemble(settings: Mapping[str, Any], whole: Mapping[str, Any], output: Path) -> Optional[Dict[str, Any]]:
    """Everything a run's report says, from the folders of its rungs alone. None while the first rung has no report.

    `settings` is the request or the run's identity. Used when a run ends and again when it is regraded, so a report that says
    anything else than its rungs do is found.
    """
    limits, metrics = limits_of(_as_request(settings)), lane.METRICS[whole["benchmark"]]
    label = settings["model"]["label"]
    latest: Dict[Any, Tuple[int, Dict[str, Any]]] = {}
    asked_at: Dict[Any, List[int]] = {item: [] for item in whole["item_ids"]}
    began: Dict[Any, bool] = {}
    rungs, reports, attempts, logs = [], [], [], {}
    before: Optional[Dict[Any, Tuple[str, str]]] = None
    again = same = repeated = 0
    waiting: Optional[int] = len(whole["item_ids"])  # how many items the next rung has to ask, or None if that is not known yet
    due = list(whole["item_ids"])  # which ones
    for place, limit in enumerate(limits):
        folder = _folder(output, limit)
        report, record = _saved(folder)
        done = _complete(folder)
        for attempt in (record or {}).get("attempts") or []:
            attempts.append({**attempt, "rung": limit})
        several = settings.get("concurrency", 1) > 1 and settings["server"]["mode"] == "managed"
        chosen = ((record or {}).get("identity") or {}).get("rung", {}).get("at_once")
        # How many at once: the first rung as the run asks; a later one as its own record says, and nothing before it has one, where that is decided when it starts.
        entry: Dict[str, Any] = {"limit": limit, "context_tokens": rung_request(_as_request(settings), limit, place)["server"].get("context_tokens"),
                                 "at_once": settings.get("concurrency", 1) if not place else record["identity"].get("concurrency", 1) if record and record.get("identity") else None if several else 1,
                                 **({"at_once_chosen": chosen} if chosen else {}),
                                 "state": "complete" if done else "incomplete" if record else "not_needed" if waiting == 0 else "not_asked_yet"}
        # A stopped rung's report says what it cost so far. Its replies count only on the first rung, which holds a row for every item:
        # on a later one, an item that it has not reached yet keeps the reply of the rung before.
        usable = done or (report if record and waiting else None)
        if usable:
            items = usable["items"]
            if [item["item_id"] for item in items] != due:  # each rung is a run of its own, so what joins them is checked here
                raise lane.HarnessError("the rung at %d tokens did not ask exactly the items whose reply ran out on the rung before it" % limit)
            texts = _texts(folder / "private", label, _narrowed(whole, [item["item_id"] for item in items]))
            for item in items if done or not place else []:
                name = item["item_id"]
                if name in latest and ran_out(latest[name][1]):
                    repeated += latest[name][1].get("output_tokens") or 0
                if item.get("model_reply") and asked_at[name]:  # a reply to a re-ask: does it begin with the one that ran out?
                    again += 1
                    held = before is not None and name in before and name in texts and continues(before[name], texts[name]) \
                        and (item.get("output_tokens") or 0) >= (latest[name][1].get("output_tokens") or 0)
                    same += held
                    began[name] = began.get(name, True) and held
                latest[name] = (limit, item)
                asked_at[name].append(limit)
            before = texts
            summary = usable["summary"]
            entry.update(asked=len(items), ended=sum(bool(item.get("model_reply")) and not ran_out(item) for item in items), ran_out=sum(map(ran_out, items)),
                         output_tokens=summary["output_tokens"], generation_seconds=summary["generation_seconds"],
                         wall_seconds=round(sum(attempt.get("wall_seconds") or 0 for attempt in record["attempts"]), 3),
                         server_starts=sum(bool(attempt.get("asked")) for attempt in record["attempts"]),
                         identity_sha256=usable["identity_sha256"], report_sha256=lane._digest(usable))
            entry["without_a_reply"] = entry["asked"] - entry["ended"] - entry["ran_out"]
            so_far = [latest[item][1] for item in whole["item_ids"] if item in latest]
            # What the run would have scored had it stopped after this rung: the harness's grades of each item's latest reply so far.
            entry["scores_up_to_here"] = lane.summarize(so_far, metrics)["scores"] if done and len(so_far) == len(whole["item_ids"]) else None
            logs.update({"%s/%d/private/%s" % (RUNGS, limit, name): digest for name, digest in usable["native_logs"].items()})
            reports.append(usable)
        waiting = entry["ran_out"] if done else 0 if waiting == 0 else None
        due = [item["item_id"] for item in done["items"] if ran_out(item)] if done else []
        rungs.append(entry)
    if not reports or len(latest) != len(whole["item_ids"]):
        return None
    items = [{**latest[item][1], "reply_limit": latest[item][0], "asked_at": asked_at[item], "continued": began.get(item)} for item in whole["item_ids"]]
    settled = all(entry["state"] in ("complete", "not_needed") for entry in rungs)
    kind, why = expected(settings)
    section = {
        "escalates": True, "limits": limits,
        # Never "continued" on the setup's word alone: every re-asked reply has to have been read and to begin with the one before it.
        "re_asks": NONE if not again else CONTINUED if kind == CONTINUED and same == again else ASKED_AGAIN,
        "re_asks_expected": kind, "re_asks_why": why, "re_asks_checked": {"replies_asked_again": again, "began_with_the_earlier_reply": same},
        "rungs": rungs, "not_ended_at_the_ceiling": rungs[-1].get("ran_out", 0) if settled else None,
        "output_tokens": sum(entry.get("output_tokens") or 0 for entry in rungs), "output_tokens_asked_again": repeated,
        "generation_seconds": round(math.fsum(entry.get("generation_seconds") or 0 for entry in rungs), 3),
        "wall_seconds": round(math.fsum(entry.get("wall_seconds") or 0 for entry in rungs), 3), "server_starts": sum(entry.get("server_starts") or 0 for entry in rungs)}
    return {"items": items, "section": section, "settled": settled, "attempts": attempts, "native_logs": logs, "first": reports[0], "summary": lane.summarize(items, metrics)}


def _as_request(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """A request, or a run's identity read as one, as far as the rungs' limits and contexts depend on it."""
    return {name: settings[name] for name in ("limits", "server", "model", FIELD, "concurrency") if name in settings}


def caveats(made: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """What is to be said beside the score of an escalated run, after the lane's own caveats."""
    section, items = made["section"], made["items"]
    found, left, checked = [], section["not_ended_at_the_ceiling"], section["re_asks_checked"]
    if left:
        found.append({"caveat": "replies_not_ended_at_the_ceiling", "items": left, "of": len(items),
                      "words": "%d of %d replies had not ended at the ceiling of %d tokens. They are not answered, and count as the harness graded what was there" % (
                          left, len(items), section["limits"][-1])})
    if section["re_asks_expected"] == CONTINUED and section["re_asks"] == ASKED_AGAIN:
        other = checked["replies_asked_again"] - checked["began_with_the_earlier_reply"]
        found.append({"caveat": "re_asks_did_not_continue", "items": other, "of": checked["replies_asked_again"],
                      "words": "%d of %d replies to a re-ask do not begin with the reply that ran out, or could not be read, although this setup should give the same reply again. "
                               "The run counts as asked again, not as continued" % (other, checked["replies_asked_again"])})
    return found


def _report(identity: Mapping[str, Any], whole: Mapping[str, Any], made: Mapping[str, Any], stopped: Optional[str]) -> Dict[str, Any]:
    """The whole run's report: the lane's fields, about each item's final reply, and the escalation beside them."""
    metrics, first, summary = lane.METRICS[whole["benchmark"]], made["first"], made["summary"]
    reason = stopped or ("finished" if made["settled"] else "stopped")
    if reason == "finished" and not summary["scores"]:
        reason = lane.RECORDED_TWICE if summary["duplicated"] else lane.TOO_MANY_WITHOUT_A_GRADE
    state = "complete" if reason == "finished" else "incomplete"
    if state != "complete":
        summary["scores"] = None
        if "without_a_grade" in summary:
            summary["without_a_grade"].update(counted_as_not_right=False, scores_if_all_were_right=None)
    report = {
        "report_version": lane.REPORT_VERSION, "state": state, "experimental": True, "evidence_tier": first["evidence_tier"], "publishable": False,
        "model_label": first["model_label"], "identity": dict(identity), "identity_sha256": lane._digest(identity),
        # The first rung's server. Each later rung had its own, with more context, and says so in its own folder.
        "requested_server": first["requested_server"], "reported_server": first["reported_server"],
        "thinking": {"requested": first["thinking"]["requested"], "verdict": lane.reasoning_verdict(first["reported_server"], summary)},
        "summary": summary, "items": made["items"], "attempts": made["attempts"],
        # About each item's final reply. What the rungs cost together is in the escalation section.
        "observed": evidence.observed(made["items"], metrics, lane._NON_BINARY, identity[FIELD]["ceiling_tokens"]) if summary["scores"] else None,
        "native_logs": made["native_logs"], FIELD: made["section"],
        **lane.diagnostic_mark(whole["benchmark"]), **lcb.where(identity), **lcb.integrity(identity)}
    if card_sampling.asked(identity):  # over the servers of all rungs
        report[card_sampling.SECTION] = card_sampling.section(report["attempts"])
    said = (lane.caveats(summary) + caveats(made)) if summary["scores"] else []
    if said:
        report["caveats"] = said
    if reason in (lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE):
        report["no_score"] = lane.no_score(summary, reason)
    if state != "complete" and reason not in (lane.TOO_MANY_WITHOUT_A_GRADE, lane.RECORDED_TWICE):
        report[FIELD]["stopped_by"] = reason  # as the stopped rung's last attempt ended, or the budget that ran out between two rungs
    return report


# Run -------------------------------------------------------------------------------------------

def _without_budgets(identity: Mapping[str, Any]) -> Dict[str, Any]:
    return {**identity, "limits": {name: value for name, value in identity["limits"].items() if name not in BUDGETS}}


def run_locked(request: Dict[str, Any], output: Path, cache: Path, resume: bool, say: Callable[[str], None], poll_seconds: float,
               beside_others: bool = False, by_this_macs_memory: bool = False, settle: Optional[Callable[..., Tuple[int, Dict[str, Any]]]] = None,
               go: Optional[lane.Go] = None) -> Dict[str, Any]:
    """Run or continue a request that names escalating reply limits. Called with the lane's locks held.
    `by_this_macs_memory`: how many at once a later limit asks is worked out from this Mac's memory. Otherwise a Mac asks as many as at first.
    `settle(ceiling, why, request)` chooses below what memory holds at a later limit, and says why: the caller's own measurement.
    `go` is the memory gate's answer for the server of the first limit that is asked now. A later one, which starts minutes or hours after it, gets an answer of its own.
    That can be for fewer at once, or lane.NoRoom, and then what was asked is kept."""
    whole = lane.load_panel(request["panel"])
    if not escalates(whole):  # one fixed limit, as without the field. The run's identity and report say that it was asked for, and why not
        return lane._run_locked(request, output, cache, resume, say, poll_seconds, beside_others, go=go)
    if lcb.request_problem(request, whole):
        raise lane.HarnessError(lcb.request_problem(request, whole))
    record_path = output / "run.json"
    previous = lane._load(record_path) if record_path.is_file() else None
    if previous and not resume:
        raise lane.HarnessError("this folder already holds a run; pass --resume to continue it, or choose a new folder")
    if resume and not previous:
        raise lane.HarnessError("there is no earlier run to resume in this folder")
    if previous and previous["state"] == "complete":
        raise lane.HarnessError("this run is already complete")
    spec = lane.harness_pins(lane.load_pins(), whole["harness"])
    home = lane.harness_home(spec, cache)
    identity = lane._identity(request, whole, lane._verified(home, spec, whole, cache, request), None)
    if previous and _without_budgets(previous["identity"]) != _without_budgets(identity):  # only the budgets may be raised
        changed = sorted(name for name in identity if _without_budgets(previous["identity"]).get(name) != _without_budgets(identity)[name])
        raise lane.HarnessError("the earlier run used a different %s; start a new folder" % ", ".join(changed))
    limits = limits_of(request)
    record = {"identity": identity, "identity_sha256": lane._digest(identity), "state": "incomplete", "attempts": (previous or {}).get("attempts", [])}
    write_json_atomic(str(record_path), record)
    asks, stopped = list(whole["item_ids"]), None
    several = request.get("concurrency", 1) if request["server"]["mode"] == "managed" else 1  # a server that somebody else started keeps its re-asks one at a time
    try:
        with lane._Stop() as stop:
            for place, limit in enumerate(limits):
                folder = _folder(output, limit)
                report = _complete(folder)
                if not report:
                    (used_seconds, used_tokens), (seconds, tokens) = _spent(output, limits), _spent(output, limits, but=limit)
                    # What this rung may use: the run's budget less what the other rungs used. Its own earlier attempts count in the lane.
                    left = {"wall_seconds": request["limits"]["wall_seconds"] - seconds, "total_output_tokens": request["limits"]["total_output_tokens"] - tokens}
                    # A budget that is used up starts no server. The run stays as it is, and goes on when it is continued with a larger one.
                    stopped = stop.reason or ("wall_time_limit" if used_seconds >= request["limits"]["wall_seconds"] else
                                              "output_token_limit" if used_tokens >= request["limits"]["total_output_tokens"] else None)
                    if stopped:
                        break
                    at_once, chosen, begun = 1, None, {}
                    if place and several > 1:
                        begun = (_saved(folder)[1] or {}).get("identity") or {}
                        if begun:  # a rung that is continued keeps what it began with
                            at_once, chosen = begun.get("concurrency", 1), begun.get("rung", {}).get("at_once")
                        else:
                            context, seen = rung_request(request, limit, place)["server"]["context_tokens"], memory_seen(_first_log(output, limits))
                            at_once, chosen = mac_slots(several, context, seen) if by_this_macs_memory else slots_that_fit(several, context, seen, free_gpu_mib())
                            if settle:
                                at_once, chosen = settle(at_once, chosen, rung_request(request, limit, place))
                    while True:
                        its_go = go
                        if go and go.ask and place:
                            its_go = go.ask(at_once, rung_request(request, limit, place)["server"]["context_tokens"], bool(begun))
                            if its_go.capped:
                                chosen, at_once = capped(chosen, at_once, its_go), its_go.at_once
                        folder.mkdir(parents=True, exist_ok=True)
                        say("reply limit %d: %d of %d items%s" % (limit, len(asks), len(whole["item_ids"]), ", %d at once" % at_once if place and several > 1 else ""))
                        names = {"limit": limit, "of": identity[FIELD]["limits"], "asks": asks, **({"at_once": chosen} if chosen else {})}
                        try:
                            report = lane._run_locked(rung_request(request, limit, place, at_once), folder, cache, (folder / "run.json").is_file(), say, poll_seconds, beside_others,
                                                      rung={"asks": asks, "left": left, "names": names}, go=its_go)
                            break
                        except lane.HarnessError as error:
                            if at_once < 2 or not str(error).startswith(NO_ROOM) or _asked_any(folder):
                                raise
                            # Most often the cards do not hold that many contexts of this size. The folder holds no reply, and a rung keeps the number it began with.
                            shutil.rmtree(folder)
                            say("the server could not load the model for %d at once; trying %d" % (at_once, at_once - 1))
                            at_once -= 1
                            chosen = {**(chosen or {"asked": several}), "used": at_once, "because": COULD_NOT_LOAD}
                    if report["state"] != "complete":
                        stopped = report["attempts"][-1]["outcome"]
                        break
                asks = [item["item_id"] for item in report["items"] if ran_out(item)]
                if not asks:
                    break
    finally:
        made = assemble(request, whole, output)
        record["attempts"] = made["attempts"] if made else [{**attempt, "rung": limit} for limit in limits for attempt in (_saved(_folder(output, limit))[1] or {}).get("attempts") or []]
        write_json_atomic(str(record_path), record)
    if not made:
        raise lane.HarnessError("interrupted before the first question" if stopped == "interrupted" else "the first rung left no report")
    report = _report(identity, whole, made, stopped)
    record["state"] = report["state"]
    write_json_atomic(str(output / "report.json"), report)
    write_json_atomic(str(record_path), record)
    return report


# Offline regrading -----------------------------------------------------------------------------

def regrade(output: Path, cache: Path, report: Mapping[str, Any]) -> Dict[str, Any]:
    """Grade the saved replies of every rung again, and compare the grades of each item's final reply.

    First the report has to be what its rungs' folders say: the same items, counts, rungs and what the re-asks were.
    Then each rung is regraded as any run of the lane is, with all of that regrade's own checks.
    """
    identity = report["identity"]
    whole = lane.load_panel(identity["panel_id"])
    if lane._digest(whole) != identity["panel_sha256"]:
        raise lane.RescoreError("the panel changed since the run", lane.REGRADE_NOT_RUN)
    problem = lcb.request_problem(identity, whole)  # before anything else: a regrade runs the saved programs again
    if problem:
        raise lane.RescoreError(problem, lane.REGRADE_NOT_RUN)
    metrics, benchmark = lane.METRICS[whole["benchmark"]], whole["benchmark"]
    spec = lane.harness_pins(lane.load_pins(), whole["harness"])
    with lane._regrade_step(lane.REGRADE_NOT_RUN):
        if lane._verified(lane.harness_home(spec, cache), spec, whole, cache, identity) != identity["harness"]:
            raise lane.HarnessError("the prepared harness is not the one that produced this run")
    reads_as = lane.REGRADE_CONTRADICTED if lane._made_by_this_code(identity, whole) else lane.REGRADE_NOT_RUN
    with lane._regrade_step(reads_as):
        made = assemble(identity, whole, output)
        if not made:
            raise lane.HarnessError("the folders of its rungs do not hold every item")
    try:
        saved = lane._load(output / "run.json")
    except (OSError, ValueError):
        saved = {}
    if lane._digest(saved.get("identity")) != lane._digest(identity) or report["identity_sha256"] != lane._digest(identity) or saved.get("state") != "complete":
        raise lane.RescoreError("the report is not what this run left behind: run.json holds other settings, or does not say that the run was completed", lane.REGRADE_CONTRADICTED)
    again = _report(identity, whole, made, None)
    if any(lane._digest(again.get(name)) != lane._digest(report.get(name)) for name in ("items", FIELD, "caveats", "native_logs", "attempts", "state", card_sampling.SECTION)) \
            or not evidence.same(again["summary"], report["summary"]) or not evidence.same(again["observed"], report.get("observed")):
        if reads_as == lane.REGRADE_NOT_RUN:
            raise lane.RescoreError("the report does not say what this version of Runner reads from the folders of its rungs, and another version made the run, so this one cannot check it", reads_as)
        raise lane.RescoreError("the report does not say what the folders of its rungs say, so it was edited", reads_as)
    results = {entry["limit"]: lane._regrade(_folder(output, entry["limit"]), cache) for entry in report[FIELD]["rungs"] if entry["state"] == "complete"}
    final = {item["item_id"]: item["reply_limit"] for item in report["items"]}
    official = any("authors_scorer" in found for result in results.values() for found in result["metrics"].values())
    comparison = {}
    for metric in metrics:
        first = [(item["scores"] or {}).get(metric) for item in report["items"]]
        held = [value for value in first if value is not None]
        comparison[metric] = {"run": math.fsum(held) / len(first) if metric in lane._CONTINUOUS else int(sum(held))}
        for name in ("harness_regrade_mismatches", *(["authors_scorer_mismatches"] if official else [])):
            comparison[metric][name] = [item for item in whole["item_ids"] if item in results[final[item]]["metrics"][metric][name]]
        if official:  # pass or fail, so another grade for an item is the other grade
            comparison[metric]["authors_scorer"] = int(sum(held)) + int(sum(1 - 2 * value for item, value in zip(whole["item_ids"], first) if item in comparison[metric]["authors_scorer_mismatches"]))
    # An item that a rung's regrade could not grade again matters here only if that rung holds its final reply.
    unread = {name: reason for limit, result in results.items() for name, reason in (result.get(lane.NOT_REGRADABLE) or {}).items()
              if name in {str(item) for item, place in final.items() if place == limit}}
    result = {"rescore_version": lane.RESCORE_VERSION, **lane.diagnostic_mark(benchmark), "identity_sha256": report["identity_sha256"], "report_sha256": lane._digest(report),
              "items": len(report["items"]), "model_server_used": False, **lcb.where(identity), **lcb.integrity(identity), "metrics": comparison,
              **({"without_a_grade": {"items": sum(item["scores"] is None for item in report["items"])}} if any(item["scores"] is None for item in report["items"]) else {}),
              "authors_scorer_commit": spec["scorers"][benchmark]["commit"] if official else None,
              "harness_regrade_identical": not any(found["harness_regrade_mismatches"] for found in comparison.values()),
              "authors_scorer_identical": not any(found["authors_scorer_mismatches"] for found in comparison.values()) if official else None,
              # Every rung was graded again. Only the grades of final replies are compared above: the others are of replies that were asked again.
              FIELD: {"rungs_regraded": sorted(results)}, **({lane.NOT_REGRADABLE: unread} if unread else {})}
    write_json_atomic(str(output / "rescore.json"), result)
    return result
