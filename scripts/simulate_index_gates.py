#!/usr/bin/env python3
"""How often does the separation gate accept a useless index component, or refuse a useful one?

Invented models answer invented questions, and the real gate code judges the result. No model
or benchmark is involved, so this says nothing about any real one. The table in
docs/index_components.md comes from:

    python3 scripts/simulate_index_gates.py --seeds 300 --models 8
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

MODE, TESTED, QUESTIONS = "paired_v1", "ifbench", 300
SCENARIOS = {
    "good": "measures the skill it is meant to measure",
    "noise": "coin flips, the same chance for every model",
    "unrelated": "a stable trait that has nothing to do with the skill",
    "copy": "exactly the skill that another component measures",
    "ceiling": "almost everything is right",
    "floor": "almost everything is wrong",
}
# Spread of ability between models, in logits: shared by all skills, and particular to one skill.
GENERAL, PARTICULAR = 0.8, 0.5


def reviewed_spec(**changes: Any) -> Dict[str, Any]:
    """The draft with every open point filled in, as a review would. For simulation and tests only."""
    spec = copy.deepcopy(index.load_spec())
    spec["confirmation_mode"] = MODE
    for part in index.judged_parts(spec):
        part.update(planned_panel={"panel_id": "panel-" + part["id"], "items": part["planned_panel"]["items"] or QUESTIONS}, reply_limit_tokens=4096)
    for question in spec["open_questions"]:
        question["decision"] = index._at(spec, question["settles"]) if question["settles"] else "made up for a test"
    spec.update(state="reviewed", review={"by": "a test"}, **changes)
    spec["spec_sha256"] = index.spec_digest(spec)
    return spec


_SPEC = reviewed_spec()


def _bits(rng: random.Random, ability: float, hardness: Sequence[float]) -> int:
    bits = 0
    for place, hard in enumerate(hardness):
        bits |= (rng.random() < 1 / (1 + math.exp(1.2 * (hard - ability)))) << place
    return bits


def make_field(seed: int, scenario: str, models: int) -> index.Field:
    rng = random.Random("%d:%s:%d" % (seed, scenario, models))
    general = [rng.gauss(0, GENERAL) for _ in range(models)]
    neighbour, own = ([value + rng.gauss(0, PARTICULAR) for value in general] for _ in range(2))
    ability = {"noise": [0.0] * models, "unrelated": [rng.gauss(0, 1) for _ in range(models)], "copy": neighbour}.get(scenario, own)
    hardness = [rng.gauss({"ceiling": -4.5, "floor": 6.0}.get(scenario, 0), 1) for _ in range(QUESTIONS)]
    passed = [_bits(rng, value, hardness) for value in ability]
    # Greedy models repeat themselves, coins do not.
    passed.append(_bits(rng, ability[0], hardness) if scenario == "noise" else passed[0])
    runs: List[index.Run] = [index.Run(
        folder="r%d" % n, setup="m%d" % (n % models), family="f%d" % (n % models // 2), checkpoint="c%d" % (n % models), strong=n % models < 4, benchmark=TESTED, panel="panel-" + TESTED,
        items=tuple(range(QUESTIONS)), mode=MODE, limit=4096, passed=bits, started=(n,)) for n, bits in enumerate(passed)]
    names = {run.setup: {"checkpoint": run.checkpoint, "family": run.family} for run in runs}
    return index.Field(_SPEC, runs, index.check_decisions([["m%d" % one, "m%d" % two] for one, two in itertools.combinations(range(models), 2)], names))


def simulate(scenario: str, models: int, seeds: Sequence[int]) -> Dict[str, float]:
    """Share of seeds with each answer of the component, and with a flag."""
    found: Counter = Counter()
    for seed in seeds:
        field = make_field(seed, scenario, models)
        results = index.gates(field, next(part for part in index.judged_parts(field.spec) if part["id"] == TESTED), MODE)
        found[index.standing(results).split(",")[0]] += 1
        found["flagged"] += bool(results["headroom_and_separation"]["flags"])
    return {name: count / len(seeds) for name, count in found.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--models", type=int, nargs="+", default=[8])
    parser.add_argument("--scenarios", nargs="+", choices=list(SCENARIOS), default=list(SCENARIOS))
    args = parser.parse_args()
    print("| Component | Models | Meets the rules | Does not | Insufficient evidence | Flagged |\n|---|---|---|---|---|---|")
    for scenario, models in itertools.product(args.scenarios, args.models):
        share = simulate(scenario, models, range(args.seeds))
        cells = ["%.1f%%" % (100 * share.get(name, 0)) for name in ("meets_the_draft_rules", "does_not_meet_the_draft_rules", "insufficient_evidence", "flagged")]
        print("| %s | %d | %s |" % (SCENARIOS[scenario], models, " | ".join(cells)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
