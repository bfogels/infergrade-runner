#!/usr/bin/env python3
"""Run the capability index for several models, one after another or one on each NVIDIA card, then compare them.

  python3 scripts/capability_index_batch.py --models spark-x2.6-4b,minicpm5-15b-a2.5b,ornith-1.5-35b-a3b --tier-name standard

Each model is one ordinary `capability_index.py run` in its own process, with its own log beside its run
folder. On a machine with two NVIDIA cards, two models that each fit one card run side by side, and a model
that needs both runs alone. When all are done, the models are compared on one page. Ctrl-C stops every run in
order, and the same command continues them. See docs/capability-index.md.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import capability_index as index  # noqa: E402

RUN = [sys.executable, str(ROOT / "scripts/capability_index.py")]
POLL = 5.0


def cards_here(kind: str) -> List[str]:
    if kind != "cuda":
        return []
    listed = index.packet.command_output("nvidia-smi", "--query-gpu=index", "--format=csv,noheader")
    return [line.strip() for line in listed.splitlines() if line.strip()]


def needs(model: Dict[str, Any], cards: List[str]) -> int:
    """How many cards a model takes: what it names, but never more than there are."""
    return max(1, min(len(cards), len(str(model.get("cards") or "0").split(","))))


def cards_for(model: Dict[str, Any], free: List[str], cards: List[str]) -> Optional[List[str]]:
    """The cards the next model gets now, lowest numbers first, or None if it has to wait.

    A model whose run folder already exists gets the cards it had before and waits for exactly those: a run is
    continued only on the cards it began on.
    """
    before = model.get("cards_before")
    if before:
        return sorted(before) if all(card in free for card in before) else None
    count = needs(model, cards)
    return sorted(free)[:count] if count <= len(free) else None


def next_to_start(queue: List[Dict[str, Any]], free: List[str], cards: List[str]) -> Optional[int]:
    """The place in the queue of the model to start now, if any.

    Models start in the order given. A model that needs every card waits for all of them, and nothing behind it
    starts in the meantime, so it cannot be kept waiting for ever by a row of small ones.
    """
    if not queue:
        return None
    if not cards:  # no NVIDIA cards: one model at a time
        return 0 if free == ["-"] else None
    return 0 if cards_for(queue[0], free, cards) is not None else None


def how_it_ended(code: int, output: Path) -> str:
    """One run's end in words. A run whose index is complete is done also when a diagnostic beside it did not finish, and says so.

    It also says whether the index is verified, and which of its scores are not. A run of diagnostics alone has no index to say it of.
    """
    if code == 0:
        path = output / "index-report.json"
        found = (json.loads(path.read_text(encoding="utf-8")).get("index") or {}) if path.is_file() else {}
        unfinished, names = found.get("diagnostics_unfinished"), list(dict.fromkeys(why["name"] for why in found.get("not_verified") or []))
        ended = "complete, verified" if found.get("verified") else "complete, not verified: %s (see its report)" % ", ".join(names) if found.get("verified") is False else "complete"
        return "%s; a diagnostic did not finish: %s" % (ended, ", ".join(unfinished)) if unfinished else ended
    return {2: "without a full index, see its report", 3: "stopped"}.get(code, "exit %d" % code)


def may_still_run(output: Path) -> bool:
    """Whether the last run in this folder ended because a program of the model's may still run. Then no other model is started."""
    path = output / "index-run.json"
    return path.is_file() and any(index.UNSETTLED in note for note in (json.loads(path.read_text(encoding="utf-8")).get("notes") or {}).values())


def report_mark(output: Path) -> Optional[tuple]:
    """Which file the report in a run folder is, so that a later look can tell whether a run wrote it anew."""
    path = output / "index-report.json"
    return (path.stat().st_ino, path.stat().st_mtime_ns) if path.is_file() else None


def left_out_because(one: Dict[str, Any]) -> Optional[str]:
    """Why a run of this call is not in the comparison, or None if it is. Only a report that this call's run wrote counts:
    a run that was refused, or that broke before its first report, leaves an earlier call's report in the folder untouched."""
    path = one["output"] / "index-report.json"
    if not path.is_file():
        return "it left no report"
    if report_mark(one["output"]) == one["report_before"]:
        return "its run wrote no report (%s); the report in its folder is from an earlier call" % how_it_ended(one["code"], one["output"]).split(",")[0]
    if (json.loads(path.read_text(encoding="utf-8")).get("index") or {}).get("value") is None:
        return "it has no index"
    return None


def tier_word(tier: str) -> str:
    """The tier in the names of folders and pages: as in an ordinary run's folder, "v0.2-standard", and under a candidate the id alone."""
    return "%s-%s" % (index.migrate.short(index.INDEX), index.tier_shown(tier).lower()) if index.DEFINITION.get("succeeds") else tier


def command(model: Dict[str, Any], args: argparse.Namespace, cards: Optional[str], shared: bool, output: Path) -> List[str]:
    words = RUN + ["run", "--model", model["given"], *index.definition.tier_arguments(index.DEFINITION, args.tier), "--output", str(output), "--files", str(Path(args.folder).resolve() / "files")]
    words += ["--index", index.INDEX] if index.DEFINITION.get("succeeds") else []  # its own --tier was read and settled here
    if cards is not None:
        words += ["--cards", cards]
    if shared:
        words += ["--share-machine"]
    for name in ("components", "slots", "terminal_bench", "python"):
        if getattr(args, name, None):
            words += ["--" + name.replace("_", "-"), str(getattr(args, name))]
    for component, one in index.DEFINITION["on_request"].items():  # what runs only with its own option, as the index's definition names it
        if "panel" in one and getattr(args, index.flag_of(component), False):
            words += [one["flag"]]
        elif "panels" in one and getattr(args, index.flag_of(component), None):
            words += [one["flag"].split()[0], str(getattr(args, index.flag_of(component)))]
    for entry in args.reply_limit or []:
        words += ["--reply-limit", entry]
    return words


def main(argv: Optional[List[str]] = None) -> int:
    """The command, which leaves the signal handlers as it found them: it may be called from a longer-lived process."""
    watched = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    before = {number: signal.getsignal(number) for number in watched} if threading.current_thread() is threading.main_thread() else {}
    try:
        return _main(argv)
    finally:
        for number, handler in before.items():
            signal.signal(number, handler if handler is not None else signal.SIG_DFL)


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", required=True, help="Comma-separated: listed models or model JSON files. In the order to run them.")
    index.tier_option(parser)
    parser.add_argument("--folder", default="index-runs", help="Where the run folders, logs and the comparison go. Default: index-runs")
    parser.add_argument("--components", help="As for `capability_index.py run`.")
    parser.add_argument("--slots", type=int, help="As for `capability_index.py run`.")
    parser.add_argument("--reply-limit", action="append", metavar="COMPONENT=TOKENS")
    parser.add_argument("--terminal-bench", metavar="TASKS", help="As for `capability_index.py run`. Such a run never shares the machine.")
    for one in index.DEFINITION["on_request"].values():
        if "panel" in one:
            parser.add_argument(one["flag"], action="store_true", help="As for `capability_index.py run`.")
        elif "panels" in one:
            parser.add_argument(one["flag"].split()[0], choices=list(one["panels"]), metavar=one["flag"].split()[1], help="As for `capability_index.py run`.")
    parser.add_argument("--python", metavar="PATH", help="As for `capability_index.py run`: a Python 3.11 to 3.13 to install the benchmark tools with.")
    parser.add_argument("--one-at-a-time", action="store_true", help="Never run two models side by side, so that times are timing evidence.")
    args = parser.parse_args(argv)
    try:
        kind = index.accelerator()
        queue = [{**index.load_model(name.strip()), "given": name.strip()} for name in args.models.split(",") if name.strip()]
    except index.IndexError_ as error:
        print("capability index: %s" % error, file=sys.stderr)
        return 2
    if len({model["label"] for model in queue}) != len(queue):
        print("capability index: two of these models have the same label", file=sys.stderr)
        return 2
    folder = Path(args.folder).resolve()
    (folder / "files").mkdir(parents=True, exist_ok=True)
    cards = cards_here(kind)
    alone = args.one_at_a_time or bool(args.terminal_bench) or len(cards) < 2
    if alone:
        cards = []
    free: List[str] = list(cards) or ["-"]
    running: List[Dict[str, Any]] = []
    done: List[Dict[str, Any]] = []
    stopping = False

    def stop(*_args: Any) -> None:
        nonlocal stopping
        stopping = True

    # A lost terminal counts as a stop too: the runs are in sessions of their own and would go on unseen.
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, stop)
    if cards:  # a run that was begun before goes on with the cards it had
        for model in queue:
            saved = folder / ("%s-%s" % (model["label"], tier_word(args.tier))) / "index-run.json"
            if saved.is_file():
                had = (json.loads(saved.read_text(encoding="utf-8")).get("setup") or {}).get("cards")
                if had and all(card in cards for card in had.split(",")):
                    model["cards_before"] = had.split(",")
    print("%d models, tier %s, %s" % (len(queue), index.tier_shown(args.tier), "one at a time" if not cards else "one on each of cards %s where they fit" % ", ".join(cards)), flush=True)
    while queue or running:
        if stopping:
            for one in running:
                if one["process"].poll() is None and not one.get("told"):
                    one["told"] = True  # once: a second signal could cut the run off while it writes its report
                    one["process"].send_signal(signal.SIGTERM)  # an orderly stop: finished replies are kept
            queue = []
        place = None if stopping else next_to_start(queue, free, cards)
        if place is not None:
            model = queue.pop(place)
            take = cards_for(model, free, cards) if cards else ["-"]
            for card in take:
                free.remove(card)
            output, log = folder / ("%s-%s" % (model["label"], tier_word(args.tier))), folder / ("%s-%s.log" % (model["label"], tier_word(args.tier)))
            given = ",".join(take) if cards else (model.get("cards") if kind == "cuda" else None)
            handle, before = log.open("ab"), report_mark(output)
            # Only a run that leaves a card to another one shares the machine, and then keeps its harnesses in a folder of its own.
            process = subprocess.Popen(command(model, args, given, bool(cards) and len(take) < len(cards), output), stdout=handle, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            running.append({"model": model, "process": process, "cards": take, "output": output, "log": log, "handle": handle, "started": time.monotonic(),
                            "report_before": before})
            print("started %s%s -> %s" % (model["label"], " on card %s" % ",".join(take) if cards else "", log), flush=True)
            continue
        time.sleep(POLL)
        for one in list(running):
            code = one["process"].poll()
            if code is None:
                continue
            running.remove(one)
            one["handle"].close()
            free.extend(one["cards"])
            done.append({**one, "code": code})
            minutes = (time.monotonic() - one["started"]) / 60
            print("%s ended after %.0f min: %s" % (one["model"]["label"], minutes, how_it_ended(code, one["output"])), flush=True)
            if code == 3 and may_still_run(one["output"]):
                stopping = True
                print("%s left something running that Runner could not end for certain, so no other model is started. See %s" % (one["model"]["label"], one["log"]), flush=True)
    if stopping:
        print("stopped. The same command continues.", flush=True)
        return 3
    reports, left_out = [], []
    for one in done:  # only runs that ended with an index in this call are compared; one that did not must not take the comparison from the others
        why = left_out_because(one)
        if why:
            left_out.append("%s (%s)" % (one["model"]["label"], why))
        else:
            reports.append(str(one["output"]))
    if left_out:
        print("not in the comparison: %s. See their logs in %s" % ("; ".join(left_out), folder), flush=True)
    if len(reports) > 1:
        page = folder / ("compare-%s.html" % tier_word(args.tier))
        code = subprocess.run(RUN + ["compare", *reports, "--html", str(page), "--json", str(folder / ("compare-%s.json" % tier_word(args.tier)))]).returncode
        return code if code else (0 if all(one["code"] == 0 for one in done) else 2)
    for one in done:  # never an earlier call's report as if it were this one's
        fresh = (one["output"] / "index-report.txt").is_file() and report_mark(one["output"]) != one["report_before"]
        print((one["output"] / "index-report.txt").read_text(encoding="utf-8") if fresh else "%s wrote no report in this call, see %s" % (one["model"]["label"], one["log"]))
    return 0 if done and all(one["code"] == 0 for one in done) else 2


if __name__ == "__main__":
    sys.exit(main())
