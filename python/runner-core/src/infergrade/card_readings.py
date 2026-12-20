"""Experimental: what nvidia-smi says about each card while one server loads, works and stops.

These are observations, not diagnoses. Two fixed queries about once per second, from before the
server starts until after it has stopped. Memory is told apart by process: what the driver counts
for the server's own processes is ours, the rest is not. Whatever nvidia-smi does not say stays
null and is named, never zero. Nothing is claimed for machines without it, such as a Mac.
See docs/endpoint_performance.md.
"""

from __future__ import annotations

import contextlib
import errno
import math
import re
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

CARDS = ("nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits")
PROGRAMS = ("nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
PROCESSES = ("ps", "-axo", "pid=,ppid=")
EVERY_SECONDS = 1.0
ANSWER_SECONDS = 10.0

NOT_MEASURED = ("nvidia_smi_missing", "nvidia_smi_did_not_answer", "no_card_listed")
# Why a figure cannot be called ours. The last two concern only use, power and temperature.
NOT_OURS = ("card_not_readable", "server_not_started_by_runner", "process_list_unreadable", "process_owner_unknown", "process_memory_not_reported", "our_processes_not_listed",
            "another_program_computing", "unlisted_memory_grew", "no_reading_before_load")
ACTIVITY_ONLY = {"another_program_computing", "unlisted_memory_grew", "no_reading_before_load"}
# Memory that no listed process holds may grow this much during the run, for the contexts of the server's own processes.
# More means that a program outside the compute list, such as a desktop or a game, used the card too.
UNLISTED_GROWTH_MIB = 1024
_MEMORY = ("used_before_load_mib", "used_after_load_mib", "used_peak_mib", "used_after_stop_mib", "lowest_free_mib", "ours_after_load_mib", "ours_peak_mib", "not_ours_peak_mib")
_ACTIVITY = ("busy_percent", "power_watts", "temperature_c")
_CARD = {"card", "name", "memory_total_mib", *_MEMORY, "used_by_this_run", "memory_attributable", "activity_attributable", "not_attributable_because", *_ACTIVITY,
         "by_minute", "samples", "largest_gap_seconds"}
_SECTION = {"source", "state", "because", "every_seconds", "samples", "samples_without_answer", "cards"}


class Card(NamedTuple):
    index: int
    name: str
    total: int
    used: int
    free: int
    activity: Tuple[Optional[float], ...]  # in the order of _ACTIVITY


class Share(NamedTuple):
    """What the process list says about one card in one sample."""
    ours: Optional[int] = 0  # MiB of the server's own processes, None if unknown
    ours_listed: bool = False
    others_listed: bool = False
    why: Optional[str] = None  # why `ours` is unknown


class Sample(NamedTuple):
    began: float
    ended: float
    cards: Mapping[str, Card]
    shares: Mapping[str, Share]


def _number(text: str, most: float) -> Optional[float]:
    """None for "[N/A]", "[Not Supported]", "[GPU is lost]" and anything else that is not a plausible reading."""
    with contextlib.suppress(ValueError):
        return float(text) if 0 <= float(text) <= most else None
    return None


def read_cards(text: str) -> Dict[str, Card]:
    """Cards by their own id, which stays here. A lost card has an error message or no number for its memory, and is left out."""
    found = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 9 or not cells[0].isdigit() or not all(cell.isdigit() for cell in cells[3:6]):
            continue
        total, used, free = map(int, cells[3:6])
        if total and used + free <= total:
            found[cells[1]] = Card(int(cells[0]), cells[2], total, used, free,
                                   (_number(cells[6], 100), _number(cells[8], 5000), _number(cells[7], 200)))
    return found


_LOST = re.compile(r"device handle for GPU(\d+):")


def unreadable_cards(text: str) -> Dict[int, Optional[str]]:
    """Cards that nvidia-smi names but cannot read, by number, with their name if it gives one."""
    found: Dict[int, Optional[str]] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == 9 and cells[0].isdigit() and not read_cards(line):
            found[int(cells[0])] = cells[2] if cells[2] and not cells[2].startswith("[") else None
        for number in _LOST.findall(line):
            found.setdefault(int(number), None)
    return found


def read_programs(text: str) -> Optional[List[Tuple[str, str, Optional[int]]]]:
    """(card id, process, MiB or None) of every listed program. None if the text is something else, such as an error.

    Empty means that no program computes. Drivers from R595 on then also exit with 1, so the exit code says nothing.
    """
    found = []
    for line in filter(str.strip, text.splitlines()):
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 3 or not cells[1].isdigit():
            return None
        found.append((cells[0], cells[1], int(cells[2]) if cells[2].isdigit() else None))
    return found


def share_of(card: str, programs: Optional[Sequence[Tuple[str, str, Optional[int]]]], owner: Mapping[str, Optional[bool]]) -> Share:
    """`owner` says for each process whether it is ours. None means nobody could tell."""
    if programs is None:
        return Share(None, why="process_list_unreadable")
    here = {process: memory for where, process, memory in programs if where == card}
    ours = [memory for process, memory in here.items() if owner[process]]
    others = any(owner[process] is False for process in here)
    if any(owner[process] is None for process in here):
        return Share(None, bool(ours), others, "process_owner_unknown")
    if None in ours:
        return Share(None, True, others, "process_memory_not_reported")
    return Share(sum(ours), bool(ours), others)  # type: ignore[arg-type]


class Watch:
    """Samples in the background. Enter it before the server starts, and leave it after the server has stopped."""

    def __init__(self, every: float = EVERY_SECONDS) -> None:
        self._every, self._samples = every, []  # type: float, List[Sample]
        self._failed, self._silent, self._missing = 0, 0, False
        self._roots: Optional[Callable[[], Sequence[Any]]] = None
        self._ours: Set[str] = set()  # processes that once led to the server
        self._unreadable: Dict[int, Optional[str]] = {}
        self._marks: Dict[str, Optional[Sample]] = {}
        self._asked: Optional[subprocess.Popen] = None
        self._lock, self._done = threading.Lock(), threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._began = self._ended = time.monotonic()
        self._epoch_ns = time.time_ns() - int(self._began * 1e9)  # to give times on the clock of the requests

    def __enter__(self) -> "Watch":
        self._began = time.monotonic()
        self.mark("before")
        if not self._missing:
            self._thread.start()
        return self

    def __exit__(self, kind: Any, *_args: Any) -> None:
        self._done.set()
        if not self._missing:
            self._thread.join(3 * ANSWER_SECONDS)
            if kind is None:
                self.mark("stopped")
        self._ended = time.monotonic()

    def follow(self, roots: Callable[[], Sequence[Any]]) -> None:
        """From now on, these processes and all they start are the server. Called again whenever a new program shows up."""
        self._roots = roots

    def mark(self, name: str) -> None:
        """Take one sample now and remember it under this name. It stays None if nvidia-smi did not answer."""
        self._marks[name] = self._sample()

    def _watch(self) -> None:
        while not self._done.wait(self._every):
            self._sample()

    def _ask(self, command: Sequence[str]) -> Optional[str]:
        """What a program printed, or None if it did not answer in time. Never waits for one that cannot be killed.

        nvidia-smi can hang inside the driver when a card has failed. A second one would only get stuck beside it.
        """
        if self._asked is not None and self._asked.poll() is None:
            return None
        process = self._asked = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        try:
            return process.communicate(timeout=ANSWER_SECONDS)[0]
        except subprocess.TimeoutExpired:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.communicate(timeout=1)
            return None

    def _sample(self) -> Optional[Sample]:
        if self._missing:
            return None
        with self._lock:
            began = time.monotonic()
            try:
                # While it loads, a server may use short-lived helpers that are gone by the time their owner is looked up.
                parents = self._parents() if self._roots and "loaded" not in self._marks else {}
                cards = self._ask(CARDS)
                programs = self._ask(PROGRAMS) if cards is not None else None
            except OSError as error:
                # Only a program that is not there or may not run is missing. Anything else, such as too many processes for a moment, is one missed sample.
                if isinstance(error, (FileNotFoundError, PermissionError)) or error.errno == errno.ENOEXEC:
                    self._missing = True
                else:
                    self._failed += 1
                return None
            found = read_cards(cards or "")
            self._unreadable.update(unreadable_cards(cards or ""))
            if not found:
                self._failed, self._silent = self._failed + 1, self._silent + (cards is None)
                return None
            listed = read_programs(programs) if programs is not None else None
            owner = self._owners({process for _card, process, _memory in listed or []}, parents)
            sample = Sample(began, time.monotonic(), found, {card: share_of(card, listed, owner) for card in found})
            self._samples.append(sample)
            return sample

    def _parents(self) -> Dict[str, str]:
        with contextlib.suppress(OSError):
            pairs = [line.split() for line in (self._ask(PROCESSES) or "").splitlines()]
            return {pair[0]: pair[1] for pair in pairs if len(pair) == 2}
        return {}

    def _owners(self, processes: Set[str], parents: Dict[str, str]) -> Dict[str, Optional[bool]]:
        """Whether each process belongs to the server, looked up again in every sample through its parents.

        A process number can be given to another program once its owner ends. So one that led to the server
        before and does not now is unknown, not ours.
        """
        if not processes or self._roots is None:
            return dict.fromkeys(processes, False)  # there is no server yet
        roots: Set[str] = set()
        with contextlib.suppress(Exception):
            roots = {str(process) for process in self._roots()}  # type: ignore[misc]
        parents = {**parents, **self._parents()}
        found: Dict[str, Optional[bool]] = {}
        for process in processes:
            line, at = set(), process
            while at in parents and at not in roots and at not in line:
                line.add(at)
                at = parents[at]
            if at in roots:
                found[process] = True
                self._ours.add(process)
            elif roots and process in parents and process not in self._ours:
                found[process] = False
            else:
                found[process] = None
        return found

    def report(self, on_cards: bool) -> Dict[str, Any]:
        """The section for a run's report. `on_cards` says whether the server was asked to use a card at all."""
        because = None
        if not self._samples:
            because = "nvidia_smi_missing" if self._missing else "nvidia_smi_did_not_answer" if self._silent and not self._unreadable else "no_card_listed"
        found = summarize(self._samples, self._marks, self._began, self._ended, self._roots is not None, on_cards, self._epoch_ns)
        read = {card["card"] for card in found}
        found += [unreadable_entry(number, name, largest_gap([], self._began, self._ended)) for number, name in sorted(self._unreadable.items()) if number not in read]
        return {"source": "nvidia-smi", "state": "not_measured" if because else "measured", "because": because, "every_seconds": self._every,
                "samples": len(self._samples), "samples_without_answer": self._failed, "cards": sorted(found, key=lambda card: card["card"])}


def unreadable_entry(number: int, name: Optional[str], gap: float) -> Dict[str, Any]:
    """A card that nvidia-smi named but never read. Nothing is known about it, so every figure is null."""
    return {"card": number, "name": name, "memory_total_mib": None, **dict.fromkeys(_MEMORY), "used_by_this_run": None, "memory_attributable": False,
            "activity_attributable": False, "not_attributable_because": ["card_not_readable"], **dict.fromkeys(_ACTIVITY), "by_minute": [], "samples": 0,
            "largest_gap_seconds": gap}


def largest_gap(samples: Sequence[Sample], began: float, ended: float) -> float:
    """The longest time that may lie between two readings, from before the server until after it. Seconds."""
    edges = [(began, began), *((sample.began, sample.ended) for sample in samples), (ended, ended)]
    return round(max(later[1] - earlier[0] for earlier, later in zip(edges, edges[1:])), 3)


def summarize(samples: Sequence[Sample], marks: Mapping[str, Optional[Sample]], began: float, ended: float, followed: bool, on_cards: bool, epoch_ns: int = 0) -> List[Dict[str, Any]]:
    """One entry per card. Pure arithmetic over the samples, so it can be checked without a card."""
    ids: Dict[str, Card] = {}
    for sample in samples:
        for card, seen in sample.cards.items():
            ids.setdefault(card, seen)
    before, loaded, finished, stopped = (marks.get(name) for name in ("before", "loaded", "finished", "stopped"))
    # For a server that Runner started, peaks count from its start. One that was already running has no "before".
    running = [sample for sample in samples if not followed or sample is not before and sample is not stopped]
    working = [sample for sample in running if loaded and finished and loaded.ended <= sample.began and sample.ended <= finished.began]
    listed = any(share.ours_listed for sample in running for share in sample.shares.values())
    return [_card(card, seen, [sample for sample in samples if card in sample.cards], [sample for sample in running if card in sample.cards],
                  [sample for sample in working if card in sample.cards], before if followed else None, loaded if followed else None, stopped if followed else None,
                  (began, ended), "server_not_started_by_runner" if not followed else "our_processes_not_listed" if on_cards and not listed else None, epoch_ns)
            for card, seen in sorted(ids.items(), key=lambda item: item[1].index)]


def _card(card: str, seen: Card, samples: Sequence[Sample], running: Sequence[Sample], working: Sequence[Sample], before: Optional[Sample], loaded: Optional[Sample],
          stopped: Optional[Sample], span: Tuple[float, float], problem: Optional[str], epoch_ns: int) -> Dict[str, Any]:
    def used(sample: Optional[Sample]) -> Optional[int]:
        return sample.cards[card].used if sample and card in sample.cards else None

    shares = [sample.shares[card] for sample in running]
    why = {problem} if problem == "server_not_started_by_runner" else {problem, *(share.why for share in shares), None if shares else "process_list_unreadable"}
    why.discard(None)
    known, others = not why, problem != "server_not_started_by_runner" and any(share.others_listed for share in shares)
    # The list is read just after the total. While memory changes, the larger of two neighboring readings keeps our own growth out of the rest,
    # and ours never counts above the larger of the two totals read beside it.
    rest = [max(0, sample.cards[card].used - max(share.ours or 0, (earlier.ours or 0) if earlier else 0))
            for sample, share, earlier in zip(running, shares, [None, *shares])]
    beside = [max(sample.cards[card].used, later.cards[card].used if later else 0) for sample, later in zip(running, [*running[1:], None])]
    ours = [min(share.ours or 0, most) for share, most in zip(shares, beside)]
    figures = {"used_before_load_mib": used(before), "used_after_load_mib": used(loaded), "used_peak_mib": max((sample.cards[card].used for sample in running), default=None),
               "used_after_stop_mib": used(stopped), "lowest_free_mib": min((sample.cards[card].free for sample in running), default=None),
               "ours_after_load_mib": next((mine for sample, mine in zip(running, ours) if sample is loaded), None) if known else None,
               "ours_peak_mib": max(ours) if known else None, "not_ours_peak_mib": max(rest) if known else None}
    # Graphics programs are not in the compute list, so their memory shows only as growth of what no listed process holds. Without a reading before
    # the server, there is nothing to grow from.
    unlisted = [left for left, share in zip(rest, shares) if not share.others_listed]
    unknown = known and (before is None or card not in before.cards) and problem != "server_not_started_by_runner"
    grew = known and not unknown and bool(unlisted) and max(unlisted) - before.cards[card].used > UNLISTED_GROWTH_MIB  # type: ignore[union-attr]
    minutes: Dict[int, List[Sample]] = {}
    for sample in working:
        minutes.setdefault(int((sample.began - working[0].began) // 60), []).append(sample)
    by_minute = [{"started_ns": epoch_ns + int(part[0].began * 1e9), "samples": len(part), **{name: figure and figure["mean"] for name, figure in _activity(card, part).items()}}
                 for part in minutes.values()]
    return {"card": seen.index, "name": seen.name, "memory_total_mib": seen.total, **figures,
            "used_by_this_run": any(share.ours_listed for share in shares) or (False if known else None),
            "memory_attributable": known, "activity_attributable": known and not others and not grew and not unknown,
            "not_attributable_because": sorted(why | ({"another_program_computing"} if others else set()) | ({"unlisted_memory_grew"} if grew else set())
                                               | ({"no_reading_before_load"} if unknown else set()), key=NOT_OURS.index),
            **_activity(card, working),
            "by_minute": by_minute, "samples": len(samples), "largest_gap_seconds": largest_gap(samples, *span)}


def _activity(card: str, samples: Sequence[Sample]) -> Dict[str, Optional[Dict[str, float]]]:
    found: Dict[str, Optional[Dict[str, float]]] = {}
    for place, name in enumerate(_ACTIVITY):
        values = [value for value in (sample.cards[card].activity[place] for sample in samples) if value is not None]
        found[name] = {"mean": round(sum(values) / len(values), 1), "peak": max(values)} if values else None
    return found


def section_problem(section: Any) -> Optional[str]:
    """Why a report's section is not one that this module writes. For readers of a report from another machine."""
    def whole(value: Any) -> bool:
        return value is None or type(value) is int and value >= 0

    def number(value: Any) -> bool:
        return type(value) in (int, float) and math.isfinite(value)

    if not isinstance(section, dict) or set(section) != _SECTION or section["source"] != "nvidia-smi" or not isinstance(section["cards"], list) \
            or not all(isinstance(card, dict) and set(card) == _CARD for card in section["cards"]):
        return "the card readings do not have the expected fields"
    measured, read = section["state"] == "measured", [card for card in section["cards"] if card["not_attributable_because"] != ["card_not_readable"]]
    if not measured and (section["state"] != "not_measured" or section["because"] not in NOT_MEASURED) or measured and section["because"] is not None \
            or measured != bool(read) or measured != bool(section["samples"]) or not whole(section["samples"]) or not whole(section["samples_without_answer"]):
        return "the card readings do not say clearly whether anything was measured"
    for card in section["cards"]:
        if type(card["card"]) is not int or not isinstance(card["by_minute"], list) or not isinstance(card["not_attributable_because"], list) \
                or not number(card["largest_gap_seconds"]) or not card["largest_gap_seconds"] > 0 or not whole(card["samples"]):
            return "a card reading does not have the expected values"
        if card not in read:
            if card != unreadable_entry(card["card"], card["name"], card["largest_gap_seconds"]) or card["name"] is not None and type(card["name"]) is not str:
                return "a card that was not read has figures"
            continue
        if type(card["name"]) is not str or not all(whole(card[name]) for name in _MEMORY) or type(card["memory_total_mib"]) is not int or card["memory_total_mib"] <= 0 \
                or not card["samples"]:
            return "a card reading does not have the expected values"
        reasons, total = card["not_attributable_because"], card["memory_total_mib"]
        if any(reason not in NOT_OURS[1:] for reason in reasons) or card["memory_attributable"] != (not set(reasons) - ACTIVITY_ONLY) \
                or card["activity_attributable"] != (not reasons) or card["memory_attributable"] != (card["ours_peak_mib"] is not None) \
                or not (card["used_by_this_run"] is True or card["used_by_this_run"] is False and not card["ours_peak_mib"] or card["used_by_this_run"] is None and reasons):
            return "a card reading contradicts itself about whose memory it is"
        pairs = ((card["used_after_load_mib"], card["used_peak_mib"]), (card["ours_after_load_mib"], card["ours_peak_mib"]), (card["ours_peak_mib"], card["used_peak_mib"]),
                 (card["used_peak_mib"], total), (card["used_before_load_mib"], total), (card["used_after_stop_mib"], total), (card["lowest_free_mib"], total),
                 (card["not_ours_peak_mib"], card["used_peak_mib"]))
        if any(None not in pair and pair[0] > pair[1] for pair in pairs) or card["used_peak_mib"] is not None and (card["lowest_free_mib"] or 0) + card["used_peak_mib"] > total:
            return "a card's memory figures contradict each other"
        for name, most in zip(_ACTIVITY, (100, 5000, 200)):
            figure = card[name]
            if figure is not None and not (isinstance(figure, dict) and set(figure) == {"mean", "peak"} and number(figure["mean"]) and number(figure["peak"])
                                           and 0 <= figure["mean"] <= figure["peak"] + 0.05 <= most + 0.05):
                return "a card reading does not have the expected values"
        minutes = card["by_minute"]
        if not all(isinstance(minute, dict) and set(minute) == {"started_ns", "samples", *_ACTIVITY} and type(minute["started_ns"]) is int
                   and type(minute["samples"]) is int and 0 < minute["samples"] <= card["samples"] for minute in minutes):
            return "a card's readings by minute do not fit the rest"
        starts = [minute["started_ns"] for minute in minutes]
        if starts != sorted(set(starts)) or any(minute[name] is not None and (card[name] is None or not number(minute[name]) or not 0 <= minute[name] <= card[name]["peak"] + 0.05)
                                                for minute in minutes for name in _ACTIVITY):
            return "a card's readings by minute do not fit the rest"
    if len({card["card"] for card in section["cards"]}) != len(section["cards"]):
        return "a card is listed twice"
    return None
