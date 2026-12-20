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
PLAIN = {"weights": 9000, "cache_per_k": 60, "read_per_k": 42, "token": 11, "wait": 0.12, "reply_wait": 0.10, "split_read": 1.15, "split_wait": 1.0,
         "small_wait": 0.6, "small_read": 1.1, "first_extra": {}, "spread": 0.12, "start_spread": 0.03, "stall": 0.0005,
         "dies": {}, "vllm_read": 1.0, "vllm_wait": 1.0}
SURFACES = {
    "smooth": {},
    "memory cliff": {"weights": 14500, "cache_per_k": 125},
    "noisy near the target": {"read_per_k": 48, "wait": 0.16, "spread": 0.25, "start_spread": 0.08},
    "splitting helps": {"weights": 31000, "cache_per_k": 60, "read_per_k": 46, "split_read": 0.9},
    "two copies help": {"read_per_k": 36, "wait": 0.75, "reply_wait": 0.3},
    "caching hides slow first questions": {"first_extra": {"two_copies": 1.75}, "spread": 0.15},
    "a server that dies": {"dies": {"two_copies": (0.3, 1.0)}},
    "a server that rarely dies": {"dies": {"two_copies": (0.05, 0.3)}},
    "too much to ask": {"read_per_k": 110, "wait": 0.5},
    "two engines": {"wait": 0.4, "reply_wait": 0.2, "vllm_wait": 0.45, "vllm_read": 1.1},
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
            "budget": {"gpu_hours": gpu_hours, "trial_seconds": 900}}
    return {**spec, **changes}


class Server:
    """One invented machine. `behaviour` is the truth; `execute` gives a noisy run of it."""

    def __init__(self, surface, seed, spec=None):
        self.rng, self.surface = random.Random("%s-%d" % (surface, seed)), surface
        self.spec = tuner.validate_spec(spec or make_spec(surface))
        self.p = {**PLAIN, **SURFACES[surface]}
        for name, spread in (("read_per_k", 0.08), ("token", 0.08), ("wait", 0.15), ("cache_per_k", 0.10), ("split_read", 0.05)):
            self.p[name] *= self.rng.lognormvariate(0, spread)
        self.dies = {layout: self.rng.uniform(low, high) for layout, (low, high) in self.p["dies"].items()}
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
        return times, reply, free, self.dies.get(setup.layout, 0.0)

    def _truth(self, setup, context, sessions):
        """The set of true limits, empty if it meets the target, and the true rate of on-time replies."""
        times, reply, free, dies = self.behaviour(setup, context, sessions)
        spread = math.hypot(self.p["spread"], self.p["start_spread"])
        target, share = self.spec["target"]["first_answer_ms"], self.spec["target"]["share"]
        on_time = {kind: (1 - self.p["stall"]) * NormalDist().cdf(math.log(target / time) / spread) for kind, time in times.items()}
        limits = {name for name, found in (("memory_limit", min(free.values()) < RESERVE_MB), ("dies", dies), ("too_slow", min(on_time.values()) < share)) if found}
        total = sum(time / 1000 * math.exp(spread ** 2 / 2) + reply for time in times.values()) / 3
        return limits, sessions * sum(on_time.values()) / 3 / total

    def execute(self, step):
        times, reply, free, dies = self.behaviour(step.setup, step.context_tokens, step.sessions)
        cards = [{"index": card["index"], "name": card["name"], "memory_total_mb": card["memory_total_mb"], "lowest_free_mb": max(0, free[card["index"]]),
                  "added_mb": card["memory_free_mb"] - free[card["index"]]} for card in self.spec["cards"]]
        both, rng = len(cards), self.rng
        if min(free.values()) < 0:
            return tuner.make_trial(self.spec, step, evidence="simulated", outcome="out_of_memory", gpu_seconds=30 * both)
        if rng.random() < dies:
            return tuner.make_trial(self.spec, step, evidence="simulated", outcome="server_died", gpu_seconds=90 * both)
        start, requests, busy = rng.lognormvariate(0, self.p["start_spread"]), [], 0.0
        for number in range(tuner.REQUESTS):
            kind = KINDS[number % 3]
            time = None if rng.random() < self.p["stall"] else times[kind] * start * rng.lognormvariate(0, self.p["spread"])
            busy += (60 if time is None else time / 1000) + reply
            requests.append(tuner.Request(kind, time, time is not None and time <= self.spec["target"]["first_answer_ms"], time is not None))
        seconds = busy / step.sessions
        return tuner.make_trial(self.spec, step, evidence="simulated", outcome="ran", gpu_seconds=(40 + seconds) * both, requests=requests, seconds=seconds,
                                longest_request_tokens=step.context_tokens - self.spec["requests"]["reply_tokens"], unexpected_reuse=0, cards=cards)

    def everything(self, cell):
        """Every setup the search could reach at one point, with the ones tuning can add."""
        options = self.spec["options"]
        return [replace(setup, cache=cache, batch=batch) for setup in tuner.setups(self.spec) for cache in options["caches"] for batch in options["batches"]]


class Borderline(Server):
    """One setup whose true share on time is known exactly, for first questions and new documents."""

    def __init__(self, share, seed):
        options = {"layouts": ["one_card"], "caches": ["native"], "batches": ["standard"]}
        super().__init__("smooth", seed, make_spec(options=options))
        self.rng, self.p = random.Random("%s-%d" % (share, seed)), {**PLAIN, "start_spread": 0.05}
        spread = math.hypot(self.p["spread"], self.p["start_spread"])
        self.time = self.spec["target"]["first_answer_ms"] / math.exp(spread * NormalDist().inv_cdf(share / (1 - self.p["stall"])))

    def behaviour(self, setup, context, sessions):
        times = {"first": self.time, "follow_up": 0.1 * self.time, "fresh": self.time}
        return {kind: time * sessions / self.spec["sessions"] for kind, time in times.items()}, 4.0, {0: 9000, 1: 24264}, 0.0


def borderline(share, seeds):
    """How often one run settles it, and how often the whole search says that the target is met."""
    one, met = Counter(), 0
    for seed in seeds:
        server = Borderline(share, seed)
        first = server.execute(tuner.Proposal(1, "layout", tuner.setups(server.spec)[0], *tuner.target_cell(server.spec)))
        one[tuner.judge(server.spec, [first]).state] += 1
        met += tuner.tune(server.spec, server.execute)[0]["state"] == "met"
    return {"true_share": share, "seeds": len(seeds), "one_run": dict(one), "search_says_met": met}


def mark(server, found):
    """Compare one answer with the truth."""
    asked, cells = tuner.target_cell(server.spec), Counter()
    able = {setup for setup in server.everything(asked) if not server.truth(setup, *asked)[0]}
    nothing = "false: said nothing meets the target" if able else "right: nothing meets the target"
    unresolved = "unresolved, though a setup meets the target" if able else "unresolved, and nothing meets the target"
    best, outcome = found["recommended"], {"not_met": nothing, "met_below_target": nothing}.get(found["state"], unresolved)
    if best:
        here = (best["context_tokens"], best["sessions"])
        limits, rate = server.truth(tuner.Setup(**best["setup"]), *here)
        if limits:
            outcome = "false: recommended a setup that fails"
            cells["warned that it died elsewhere"] += any("may be unstable" in note for note in found["notes"])
        elif here == asked:
            top = max(server.truth(setup, *asked)[1] for setup in able)
            faster = {setup.name for setup in able if server.truth(setup, *asked)[1] * 0.95 > rate}
            named = {*found["unconfirmed_but_faster"], *(entry["name"] for entry in found["not_tested"])}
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


OUTCOMES = ("best", "works, and says a faster one is open", "works, but a faster one exists", "right: nothing meets the target",
            "unresolved, though a setup meets the target", "unresolved, and nothing meets the target", "false: recommended a setup that fails", "false: said nothing meets the target")


def study(surface, seeds, gpu_hours=4.0):
    counts, cells, hours, runs, over, simple = Counter(), Counter(), [], [], 0, 0
    for seed in seeds:
        server = Server(surface, seed, make_spec(surface, gpu_hours))
        found, trials = tuner.tune(make_spec(surface, gpu_hours), server.execute)
        outcome, notes = mark(server, found)
        counts[outcome] += 1
        cells.update(notes)
        hours.append(found["budget"]["used_gpu_hours"])
        runs.append(len(trials))
        over += hours[-1] > gpu_hours
        simple += simple_tuner(Server(surface, seed, make_spec(surface, gpu_hours)))
    return {"surface": surface, "seeds": len(hours), "gpu_hours": gpu_hours, "outcomes": {name: counts[name] for name in OUTCOMES}, "cells": dict(cells),
            "median_gpu_hours": round(median(hours), 2), "most_gpu_hours": round(max(hours), 2), "median_runs": median(runs), "over_budget": over, "false_with_one_run_each": simple}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--gpu-hours", type=float, default=4.0)
    parser.add_argument("--surface", choices=sorted(SURFACES))
    parser.add_argument("--borderline", action="store_true", help="Study one setup close to the target instead.")
    chosen = parser.parse_args()
    print(tuner.SIMULATED)
    for share in (0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995) if chosen.borderline else ():
        print(json.dumps(borderline(share, range(chosen.seeds))), flush=True)
    for name in () if chosen.borderline else [chosen.surface] if chosen.surface else SURFACES:
        print(json.dumps(study(name, range(chosen.seeds), chosen.gpu_hours)), flush=True)
