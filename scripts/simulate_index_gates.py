#!/usr/bin/env python3
"""How often do the draft gates accept a useless index component, or refuse a useful one?

Invented models answer invented questions, and the real gate code judges the result. No
model or benchmark is involved, so this says nothing about any real one. The table in
docs/index_components.md comes from here:

    python3 scripts/simulate_index_gates.py --seeds 400 --models 8 60 120
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import itertools
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/runner-core/src"))

from infergrade import index_components as index  # noqa: E402

MODE, TESTED = "reference_v1", "ifbench"
QUESTIONS = {"terminal_bench": 89, "scicode": 65, "bbeh_mini": 460, "mmlu_pro": 1000, "mrcr": 300, "ifbench": 300}
OUTSIDE = 541  # questions in each benchmark outside the index
SCENARIOS = {
    "good": "measures a skill that its neighbour does not",
    "noise": "coin flips, the same chance for every model",
    "unrelated": "a stable trait that has nothing to do with the task",
    "copy": "the same skill as its neighbour once more, with new questions",
    "ceiling": "almost everything is right",
}
# Spread of ability between models, in logits: shared by all skills, and particular to one skill.
GENERAL, PARTICULAR = 0.8, 0.5


def reviewed_spec(**changes: Any) -> Dict[str, Any]:
    """The draft with every open point filled in, as a review would. For simulation and tests only."""
    spec = copy.deepcopy(index.load_spec())
    for part in index.headline(spec):
        part.update(planned_panel={"panel_id": "panel-" + part["id"], "items": QUESTIONS[part["id"]]}, reply_limit_tokens=16384, checked_by=["outside_" + part["category"]])
    spec["outcomes"] = {category["id"]: "outside_" + category["id"] for category in spec["categories"]}
    for question in spec["open_questions"]:
        question["decision"] = "made up for a test"
    spec.update(state="reviewed", review={"by": "a test"}, **changes)
    spec["spec_sha256"] = index.spec_digest(spec)
    return spec


def _bits(rng: random.Random, ability: float, hardness: Sequence[float]) -> int:
    bits = 0
    for place, hard in enumerate(hardness):
        bits |= (rng.random() < 1 / (1 + math.exp(1.2 * (hard - ability)))) << place
    return bits


def make_field(seed: int, scenario: str, models: int, own_questions: bool = False) -> index.Field:
    """Two skills per category, one per component. The outside benchmark of a category needs both."""
    rng, spec = random.Random("%d:%s:%d" % (seed, scenario, models)), _SPECS[own_questions]
    general = [rng.gauss(0, GENERAL) for _ in range(models)]
    skill = {(category["id"], n): [value + rng.gauss(0, PARTICULAR) for value in general] for category in spec["categories"] for n in (0, 1)}
    runs: List[index.Run] = []

    def add(benchmark: str, panel: str, passed: Sequence[int], count: int, start: float) -> None:
        for model, bits in enumerate(passed):
            runs.append(index.Run(setup="m%d" % model, family="f%d" % (model // 2), checkpoint="c%d" % model, strong=model < 4, benchmark=benchmark, panel=panel,
                                  items=tuple("%s:%d" % (panel, n) for n in range(count)), mode=MODE, limit=16384, passed=bits, started=(start + len(runs),)))

    places: Counter = Counter()
    for part in index.headline(spec):
        count, home = QUESTIONS[part["id"]], part["category"]
        ability, hardness = skill[home, places[home]], [rng.gauss(0, 1) for _ in range(count)]
        places[home] += 1
        if part["id"] == TESTED:
            if scenario in ("noise", "unrelated"):
                ability = [0.0 if scenario == "noise" else rng.gauss(0, 1) for _ in range(models)]
            elif scenario == "copy":
                ability = skill[home, 0]
            elif scenario == "ceiling":
                hardness = [hard - 4.5 for hard in hardness]
        passed = [_bits(rng, value, hardness) for value in ability]
        add(part["benchmark"], "panel-" + part["id"], passed, count, 0)
        if part["id"] == TESTED:
            again = [_bits(rng, ability[0], hardness)] if scenario == "noise" else passed[:1]  # greedy models repeat themselves, coins do not
            add(part["benchmark"], "panel-" + part["id"], again, count, 1e6)
            more = [hard - (4.5 if scenario == "ceiling" else 0) for hard in (rng.gauss(0, 1) for _ in range(2 * count))]
            add(part["benchmark"], "more-" + part["id"], [_bits(rng, value, more) for value in ability], 2 * count, 2e6)
    for category in spec["categories"]:
        half = OUTSIDE // 2
        first, second = ([rng.gauss(0, 1) for _ in range(size)] for size in (half, OUTSIDE - half))
        passed = [_bits(rng, skill[category["id"], 0][model], first) | _bits(rng, skill[category["id"], 1][model], second) << half for model in range(models)]
        add("outside_" + category["id"], "outside-" + category["id"], passed, OUTSIDE, 3e6)
    apart = [(one, one + 2) for start in range(0, models - 3, 4) for one in (start, start + 1)]  # no model twice, never one family
    rest = [found for found in itertools.combinations(range(models), 2) if found not in apart] if models <= 8 else []
    names = {run.setup: {"checkpoint": run.checkpoint, "family": run.family} for run in runs}
    return index.Field(spec, runs, index.check_decisions([["m%d" % one, "m%d" % two] for one, two in apart + rest], names))


def _own_questions_judge() -> Dict[str, Any]:
    spec = reviewed_spec()
    for part in index.headline(spec):
        part["checked_by"] = [part["benchmark"]]
    spec["spec_sha256"] = index.spec_digest(spec)
    return spec


_SPECS = {False: reviewed_spec(), True: _own_questions_judge()}


def simulate(scenario: str, models: int, seeds: Sequence[int], own_questions: bool = False) -> Dict[str, Any]:
    """Share of seeds with each answer, per gate and for the component. `value` sums what the added value gate counted."""
    found: Dict[str, Counter] = {name: Counter() for name in (*index.GATES, "component")}
    value = Counter()
    for seed in seeds:
        field = make_field(seed, scenario, models, own_questions)
        results = index.gates(field, next(part for part in index.headline(field.spec) if part["id"] == TESTED), MODE)
        for name, gate in results.items():
            found[name][gate["result"]] += 1
        found["component"][index.standing(results)] += 1
        value.update({name: results["added_value"].get(name, 0) for name in ("independent", "right_only_with_it", "right_only_without_it")})
    return {**{name: {answer: count / len(seeds) for answer, count in counts.items()} for name, counts in found.items()}, "value": dict(value)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--models", type=int, nargs="+", default=[8, 60])
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--own-questions", action="store_true", help="Check calls on more questions of the same benchmark, not on an outside one.")
    args = parser.parse_args()
    print("| Component | Models | Headroom and separation: pass / fail | Added value: pass / fail | Ranking safety: pass / fail | Let in | Kept out | Insufficient evidence | Decisions right only with it / only without it |")
    print("|---|---|---|---|---|---|---|---|---|")
    for scenario, models in itertools.product(args.scenarios, args.models):
        share = simulate(scenario, models, range(args.seeds), args.own_questions)
        cells = ["%.1f%% / %.1f%%" % (100 * share[gate].get("pass", 0), 100 * share[gate].get("fail", 0)) for gate in index.GATES[2:]]
        cells += ["%.1f%%" % (100 * share["component"].get(answer, 0)) for answer in ("passes_every_gate", "kept_out", "insufficient_evidence")]
        value = share["value"]
        cells.append(" / ".join("%.1f%%" % (100 * value[name] / max(1, value["independent"])) for name in ("right_only_with_it", "right_only_without_it")))
        print("| %s | %d | %s |" % (scenario, models, " | ".join(cells)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
