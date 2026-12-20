"""Invented servers with a known answer, to test the endpoint tuner. Nothing here is a measurement.

  PYTHONPATH=python/runner-core/src:python/runner-core/tests python3 python/runner-core/tests/simulated_endpoints.py --seeds 300

prints the rates in docs/endpoint_tuner.md. Each surface is an idea of how setups could
differ, not a model of any engine. Every seed also moves its speeds and sizes a little.
"""
import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import json
import math
import random
from statistics import NormalDist, median

from infergrade import endpoint_tuner as tuner

KINDS = ("first", "follow_up", "fresh")
CARD_MB, RESERVE_MB = 24564, 2048
# What each surface changes from this plain server. Times are in ms, sizes in MB.
# Ranges by layout are drawn once per seed. `heat` slows a run down while it goes on, `tired` the run after one that used both cards.
PLAIN = {"weights": 9000, "cache_per_k": 60, "read_per_k": 42, "token": 11, "wait": 0.12, "reply_wait": 0.10, "split_read": 1.15, "split_wait": 1.0,
         "small_wait": 0.6, "small_read": 1.1, "first_extra": {}, "spread": 0.12, "start_spread": 0.03, "stall": 0.0005,
         "fails": {}, "slow_starts": {}, "slow_by": 2.0, "heat": (0, 0), "heat_seconds": 900, "tired": 1.0, "bursts": (0, 0), "burst": (1, 1),
         "vllm_read": 1.0, "vllm_wait": 1.0}
SURFACES = {
    "smooth": {},
    "memory cliff": {"weights": 14500, "cache_per_k": 125},
    "noisy near the target": {"read_per_k": 48, "wait": 0.16, "spread": 0.25, "start_spread": 0.08},
    "splitting helps": {"weights": 31000, "cache_per_k": 60, "read_per_k": 46, "split_read": 0.9},
    "two copies help": {"read_per_k": 36, "wait": 0.75, "reply_wait": 0.3},
    "caching hides slow first questions": {"first_extra": {"two_copies": 1.75}, "spread": 0.15},
    "two engines": {"wait": 0.4, "reply_wait": 0.2, "vllm_wait": 0.45, "vllm_read": 1.1},
    "too much to ask": {"read_per_k": 110, "wait": 0.5},
    "fails in 30 to 100% of starts": {"fails": {"two_copies": (0.3, 1.0)}},
    "fails in 5 to 30% of starts": {"fails": {"two_copies": (0.05, 0.3)}},
    "slow in 10 to 40% of starts": {"slow_starts": {"two_copies": (0.1, 0.4)}},
    **{"slows down, time constant %d minutes" % minutes: {"read_per_k": 50, "heat": (0.3, 0.8), "heat_seconds": 60 * minutes} for minutes in (5, 15, 30)},
    "slow after a run on both cards": {"tired": 1.6},
    "late answers come in bursts": {"bursts": (0.04, 0.10), "burst": (8, 20)},
}
SHARES = {"caching hides slow first questions": 0.9}


def make_spec(surface="smooth", gpu_hours=4.0, **changes):
    plain = {**PLAIN, **SURFACES[surface]}
    engines = {"llama_cpp": {}, **({"vllm": {}} if surface == "two engines" else {})}
    models = [{"label": "invented-gguf", "format": "gguf", "path": "/invented", "sha256": "0" * 64, "size_bytes": int(plain["weights"] * 1024 * 1024)}]
    if "vllm" in engines:
        models.append({**models[0], "label": "invented-safetensors", "format": "safetensors"})
    spec = {"spec_version": tuner.SPEC_VERSION, "evidence": "simulated",
            "cards": [{"index": n, "name": "Simulated card", "memory_total_mb": CARD_MB, "memory_free_mb": CARD_MB - 300} for n in (0, 1)],
            "models": models, "engines": engines, "options": {"layouts": list(tuner.LAYOUTS), "caches": list(tuner.CACHES), "batches": list(tuner.BATCHES)},
            "workload": tuner.SIMULATED_WORKLOAD, "requests": {"longest_tokens": 15360, "reply_tokens": 512, "thinking": False}, "sessions": 4,
            "target": {"first_answer_ms": 1500, "share": SHARES.get(surface, 0.95)}, "reserve_mb_per_card": RESERVE_MB, "objective": "on_time_per_second",
            "budget": {"gpu_hours": gpu_hours, "trial_seconds": 600}}
    return {**spec, **changes}


def tune(spec_payload, execute, quality=None):
    """Run a whole search. `execute` gives the result of one proposal."""
    spec = tuner.validate_spec(spec_payload)
    checks, trials = tuner.validate_quality(spec, quality) if quality is not None else {}, []
    while True:
        step = tuner.Book(spec, trials, checks).next()
        if isinstance(step, tuner.Stop):
            return tuner.answer(spec, trials, checks), trials
        trials.append(execute(step))


class Server:
    """One invented machine. `behaviour` and `_truth` are the truth; `execute` gives a noisy run of it."""

    def __init__(self, surface, seed, spec=None):
        self.rng, self.surface = random.Random("%s-%d" % (surface, seed)), surface
        self.spec = tuner.validate_spec(spec or make_spec(surface))
        self.p = {**PLAIN, **SURFACES[surface]}
        for name, spread in (("read_per_k", 0.08), ("token", 0.08), ("wait", 0.15), ("cache_per_k", 0.10), ("split_read", 0.05)):
            self.p[name] *= self.rng.lognormvariate(0, spread)
        self.fails, self.slow = ({layout: self.rng.uniform(*span) for layout, span in self.p[name].items()} for name in ("fails", "slow_starts"))
        self.heat, self.late_share, self.burst = self.rng.uniform(*self.p["heat"]), self.rng.uniform(*self.p["bursts"]), self.rng.randint(*self.p["burst"])
        self.after_both = False
        self.truth = lru_cache(maxsize=None)(self._truth)

    def behaviour(self, setup, context, sessions):
        p, split = self.p, setup.layout == "split"
        each = math.ceil(sessions / 2) if setup.layout == "two_copies" else sessions
        wait = p["wait"] * (p["split_wait"] if split else 1) * (p["small_wait"] if setup.batch == "small" else 1)
        read = p["read_per_k"] * (p["split_read"] if split else 1) * (p["small_read"] if setup.batch == "small" else 1)
        if setup.engine == "vllm":
            wait, read = wait * p["vllm_wait"], read * p["vllm_read"]
        tokens = context - self.spec["requests"]["reply_tokens"]
        whole = 60 + read * tokens / 1000 * (1 + wait * (each - 1))
        times = {"first": whole * p["first_extra"].get(setup.layout, 1), "follow_up": 60 + 0.1 * (whole - 60), "fresh": whole}
        reply = 0.6 * self.spec["requests"]["reply_tokens"] * p["token"] * (1.1 if split else 1) * (1 + p["reply_wait"] * (each - 1)) / 1000
        cache = p["cache_per_k"] * context / 1000 * each * (0.53 if setup.cache == "reduced" else 1)
        added = p["weights"] + cache + 900
        used = tuner.cards_for(self.spec, setup)
        free = {card["index"]: int(card["memory_free_mb"] - (added / (2 if split else 1) if card["index"] in used else 0)) for card in self.spec["cards"]}
        return times, reply, free

    def _truth(self, setup, context, sessions):
        """The set of true limits, empty if it meets the target, and the true rate of on-time replies.

        Truth means many starts and hours of use, so a server that slows down is judged warm.
        """
        times, reply, free = self.behaviour(setup, context, sessions)
        spread, target, share = math.hypot(self.p["spread"], self.p["start_spread"]), self.spec["target"]["first_answer_ms"], self.spec["target"]["share"]
        slow, warm = self.slow.get(setup.layout, 0.0), 1 + self.heat

        def on_time(kind, factor):
            return (1 - self.p["stall"]) * (1 - self.late_share) * NormalDist().cdf(math.log(target / (times[kind] * factor)) / spread)
        shares = {kind: (1 - slow) * on_time(kind, warm) + slow * on_time(kind, warm * self.p["slow_by"]) for kind in times}
        limits = {name for name, found in (("memory_limit", min(free.values()) < RESERVE_MB), ("fails", self.fails.get(setup.layout)), ("too_slow", min(shares.values()) < share)) if found}
        total = sum(time / 1000 * warm * math.exp(spread ** 2 / 2) + reply * warm for time in times.values()) / 3
        return limits, sessions * sum(shares.values()) / 3 / total

    def execute(self, step):
        times, reply, free = self.behaviour(step.setup, step.context_tokens, step.sessions)
        cards = [{"index": card["index"], "name": card["name"], "memory_total_mb": card["memory_total_mb"], "lowest_free_mb": max(0, free[card["index"]]),
                  "added_mb": card["memory_free_mb"] - free[card["index"]]} for card in self.spec["cards"]]
        both, rng = len(cards), self.rng
        before, self.after_both = self.after_both, len(tuner.cards_for(self.spec, step.setup)) == 2
        if min(free.values()) < 0:
            return tuner.trial_without_report(self.spec, step, "invented: out of memory")
        if rng.random() < self.fails.get(step.setup.layout, 0.0):  # half never come up, which leaves a log and no report
            if rng.random() < 0.5:
                return tuner.trial_without_report(self.spec, step, "error: could not load model")
            return tuner.make_trial(self.spec, step, evidence="simulated", outcome="server_died", gpu_seconds=90 * both)
        start = rng.lognormvariate(0, self.p["start_spread"]) * (self.p["tired"] if before else 1)
        start *= self.p["slow_by"] if rng.random() < self.slow.get(step.setup.layout, 0.0) else 1
        begins = 1 - (1 - self.late_share) ** (1 / self.burst)  # the chance that a burst starts at any one request
        bursts = [rng.random() < begins for _ in range(tuner.REQUESTS * step.rounds + self.burst)]
        requests, busy, limit = [], 0.0, tuner.long_limit(self.spec) if step.purpose == "long" else tuner.run_limit(self.spec, step.sessions)
        for number in range(tuner.REQUESTS * step.rounds):
            kind, factor = KINDS[number % 3], start * (1 + self.heat * (1 - math.exp(-busy / step.sessions / self.p["heat_seconds"])))
            time = None if rng.random() < self.p["stall"] else times[kind] * factor * rng.lognormvariate(0, self.p["spread"])
            if time is not None and any(bursts[number:number + self.burst]):
                time = 3.0 * self.spec["target"]["first_answer_ms"]
            busy += (60 if time is None else time / 1000) + reply * factor
            if busy / step.sessions > limit:
                requests.append(tuner.Request(kind, None, None, False))
                continue
            requests.append(tuner.Request(kind, time, time is not None and time <= self.spec["target"]["first_answer_ms"], time is not None))
        seconds, cut = min(busy / step.sessions, limit), any(request.on_time is None for request in requests)
        return tuner.make_trial(self.spec, step, evidence="simulated", outcome="ran", gpu_seconds=min(40 + seconds, limit) * both, requests=requests, seconds=seconds,
                                longest_request_tokens=step.context_tokens - self.spec["requests"]["reply_tokens"], unexpected_reuse=0, cards=cards,
                                cannot_pass=tuner.TIME_LIMIT if cut else None)

    def everything(self, cell):
        """Every setup the search could reach at one point, with the ones tuning can add."""
        options = self.spec["options"]
        return [replace(setup, cache=cache, batch=batch) for setup in tuner.setups(self.spec) for cache in options["caches"] for batch in options["batches"]]


class Borderline(Server):
    """One setup whose true share on time is known exactly, for first questions and new documents.

    With `burst`, answers are far from the limit except for late ones, which come that many at a time.
    """

    def __init__(self, share, seed, burst=0):
        options = {"layouts": ["one_card"], "caches": ["native"], "batches": ["standard"]}
        super().__init__("smooth", seed, make_spec(options=options))
        self.rng, self.p = random.Random("%s-%d" % (share, seed)), {**PLAIN, "start_spread": 0.05}
        spread = math.hypot(self.p["spread"], self.p["start_spread"])
        self.time = self.spec["target"]["first_answer_ms"] / math.exp(spread * NormalDist().inv_cdf(share / (1 - self.p["stall"])))
        if burst:
            self.p["stall"], self.burst, self.late_share, self.time = 0.0, burst, 1 - share, 700.0

    def behaviour(self, setup, context, sessions):
        times = {"first": self.time, "follow_up": 0.1 * self.time, "fresh": self.time}
        return {kind: time * sessions / self.spec["sessions"] for kind, time in times.items()}, 4.0, {0: 9000, 1: 24264}


def borderline(share, seeds, burst=0):
    """How often one run settles it, and how often the whole search says that the target is met."""
    one, short, met = Counter(), 0, 0
    for seed in seeds:
        server = Borderline(share, seed, burst)
        first = server.execute(tuner.Proposal(1, "layout", tuner.setups(server.spec)[0], *tuner.target_cell(server.spec)))
        one[tuner.judge(server.spec, [first]).state] += 1
        found, trials = tune(server.spec, server.execute)
        short += before_the_long_run(server, trials)[0]["state"] in ("met", "met_in_short_tests")
        met += found["state"] == "met"
    return {"true_share": share, "late_at_a_time": burst, "seeds": len(seeds), "one_run": dict(one), "met_in_short_tests": short, "search_says_met": met}


def before_the_long_run(server, trials):
    """The answer as it was when only short tests had run, and the GPU-hours until then."""
    until = next((number for number, trial in enumerate(trials) if trial.proposal.purpose == "long"), len(trials))
    return tuner.answer(server.spec, trials[:until]), sum(trial.gpu_seconds for trial in trials[:until]) / 3600


def mark(server, found):
    """Compare one answer with the truth."""
    asked, cells = tuner.target_cell(server.spec), Counter()
    able = {setup for setup in server.everything(asked) if not server.truth(setup, *asked)[0]}
    nothing = "false: said nothing meets the target" if able else "right: nothing meets the target"
    unresolved = "unresolved, though a setup meets the target" if able else "unresolved, and nothing meets the target"
    best, outcome = found["best"], {"not_met": nothing, "met_below_target": nothing, "met_below_target_in_short_tests": nothing}.get(found["state"], unresolved)
    if best:
        here = (best["context_tokens"], best["sessions"])
        limits, rate = server.truth(tuner.Setup(**best["setup"]), *here)
        if limits:
            outcome = "false: recommended a setup that fails"
            cells["warned that it failed elsewhere"] += bool(best["reliability"]["at_other_loads"]["failed"])
        elif here == asked:
            top = max(server.truth(setup, *asked)[1] for setup in able)
            faster = {setup.name for setup in able if server.truth(setup, *asked)[1] * 0.95 > rate}
            named = {*found["still_open"]["faster"], *(entry["name"] for entry in found["not_tested"] if entry["reason"] is None)}
            outcome = "best" if rate >= 0.95 * top else "works, and says a faster one is open" if faster & named else "works, but a faster one exists"
    for cell in found["grid"]:
        if cell["state"] in ("meets_target", "too_slow", "memory_limit"):
            limits = server.truth(tuner.Setup(**(best or found["best_unconfirmed"])["setup"]), cell["context_tokens"], cell["sessions"])[0]
            cells[cell["state"]] += 1
            cells["false " + cell["state"]] += bool(limits) if cell["state"] == "meets_target" else cell["state"] not in limits
    return outcome, cells


def simple_tuner(server):
    """What the rules are worth: one run per layout, judged by the average share alone. The fastest that passes wins."""
    asked, passed = tuner.target_cell(server.spec), {}
    for number, setup in enumerate(tuner.setups(server.spec), start=1):
        trial = server.execute(tuner.Proposal(number, "layout", setup, *asked))
        if trial.outcome == "ran" and sum(bool(row.on_time) for row in trial.requests) >= server.spec["target"]["share"] * tuner.REQUESTS \
                and min(card["lowest_free_mb"] for card in trial.cards) >= RESERVE_MB:
            passed[setup] = trial.rate
    return bool(passed) and bool(server.truth(max(passed, key=passed.get), *asked)[0])


OUTCOMES = ("best", "works, and says a faster one is open", "works, but a faster one exists", "right: nothing meets the target", "met in short tests only",
            "unresolved, though a setup meets the target", "unresolved, and nothing meets the target", "false: recommended a setup that fails", "false: said nothing meets the target")


def study(surface, seeds, gpu_hours=4.0, starts=None, minutes=None):
    """Many searches on one surface. `starts` and `minutes` try other settings than the tuner's own."""
    counts, cells, hours, short_hours, runs, seconds, over, simple, short = Counter(), Counter(), [], [], [], [], 0, 0, 0
    own, tuner.STARTS = tuner.STARTS, (starts, starts + 2) if starts else tuner.STARTS
    try:
        for seed in seeds:
            spec = make_spec(surface, gpu_hours)
            spec["budget"].update({"long_run_minutes": minutes} if minutes else {})
            server = Server(surface, seed, spec)
            found, trials = tune(spec, server.execute)
            outcome, notes = mark(server, found)
            counts["met in short tests only" if found["best"] and not found["recommended"] else outcome] += 1
            cells.update(notes)
            early, spent = before_the_long_run(server, trials)
            short += mark(server, early)[0].startswith("false")
            short_hours.append(spent)
            hours.append(found["budget"]["used_gpu_hours"])
            runs.append(len(trials))
            seconds += [trial.seconds for trial in trials if trial.seconds and trial.proposal.purpose != "long"]
            over += hours[-1] > gpu_hours
            simple += simple_tuner(Server(surface, seed, make_spec(surface, gpu_hours)))
    finally:
        tuner.STARTS = own
    return {"surface": surface, "seeds": len(hours), "gpu_hours": gpu_hours, "starts": starts, "long_run_minutes": minutes, "outcomes": {name: counts[name] for name in OUTCOMES},
            "cells": dict(cells), "false_before_the_long_run": short, "median_gpu_hours": round(median(hours), 2), "median_gpu_hours_before_the_long_run": round(median(short_hours), 2),
            "most_gpu_hours": round(max(hours), 2), "median_runs": median(runs), "median_seconds_under_load": round(median(seconds)), "over_budget": over, "false_with_one_run_each": simple}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--gpu-hours", type=float, default=4.0)
    parser.add_argument("--surface", choices=sorted(SURFACES))
    parser.add_argument("--minutes", type=int, help="Length of the long run, instead of the default.")
    parser.add_argument("--borderline", action="store_true", help="Study one setup close to the target instead.")
    parser.add_argument("--cost", action="store_true", help="What more starts or a longer run would buy, with no limit on the budget.")
    chosen = parser.parse_args()
    print(tuner.SIMULATED)
    if chosen.borderline:
        for share, burst in [(share, 0) for share in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995)] + [(share, burst) for share in (0.90, 0.94) for burst in (1, 8, 20)]:
            print(json.dumps(borderline(share, range(chosen.seeds), burst)), flush=True)
    elif chosen.cost:
        for name in ("slow in 10 to 40% of starts", "fails in 5 to 30% of starts", "late answers come in bursts"):
            for starts, minutes in [(n, None) for n in (3, 6, 9, 12, 16, 20)] + [(None, n) for n in (40, 60, 120)]:
                print(json.dumps(study(name, range(chosen.seeds), 1000.0, starts, minutes)), flush=True)
    else:
        for name in [chosen.surface] if chosen.surface else SURFACES:
            print(json.dumps(study(name, range(chosen.seeds), chosen.gpu_hours, minutes=chosen.minutes)), flush=True)
