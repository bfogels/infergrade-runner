"""Several setups against one, with everything that matters fixed before the results are seen. Experimental, and no verdict uses it.

A plan names the setups, the margin, the claim, the unit and the questions with their IDs. Each setup then gets one answer: the planned claim,
"damage beyond the margin", "gain beyond the margin" or "unresolved". Damage and gain are treated alike, so exchanging the two sides mirrors them.
The chance that any answer in the whole list is wrong is at most `alpha`: half for the claim, and half for damage and gain together, each
half with Holm's correction over all planned setups. That needs no assumption about how the setups' results are related.

How the questions were chosen decides what the answer is about, what it assumes, and which test may be used:

| `drawn` | The answer is about | It assumes | Test |
|---|---|---|---|
| random_sample | what these runs would have shown on the whole pool | that the draw had nothing to do with the answers | pool_margin for right or wrong answers to single questions, else unit_margin |
| stratified_sample | the same for the pools, each weighted by its number of questions here | the same | unit_margin |
| fixed_set | exactly these questions | that the units are independent of each other | unit_margin |

The plan names the setups only. What ties a name to weights, a build and settings is the caller's work, see planned_runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Dict, Mapping, Optional, Sequence

from . import exact_margin, pool_margin, unit_margin
from .paired_analysis import holm_adjusted_p

PLAN_VERSION = "infergrade.comparison_plan.experimental_v2"
DECISION_VERSION = "infergrade.comparison_plan_decision.experimental_v2"
NO_DAMAGE, EQUIVALENT, UNRESOLVED = "no_damage_beyond_margin", "equivalent_within_margin", "unresolved"
DAMAGE, GAIN = "damage_beyond_margin", "gain_beyond_margin"
_QUESTIONS = {"drawn": ("random_sample", "stratified_sample", "fixed_set"), "unit": ("question", "group"), "grades": ("right_or_wrong", "fractions")}
_FIELDS = {"plan_version", "comparator", "candidates", "claim", "margin", "alpha", "expected_spread", "questions"}
MOST_SETUPS, MOST_QUESTIONS = 100, 100_000

# One setup's changes, candidate minus comparator: unit -> the change of each of its questions. None if there is no usable result.
Changes = Mapping[str, Sequence[float]]


class PlanError(ValueError):
    """The plan is not complete, or the results do not fit it."""


def _need(good: Any, message: str) -> None:
    if not good:
        raise PlanError(message)


def _name(value: Any) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 200 and value == value.strip() and value.isprintable()


def _fraction(value: Any, top: float) -> bool:
    return type(value) in (int, float) and 0 < value <= top


def _whole(value: Any, top: int) -> bool:
    return type(value) is int and 1 <= value <= top


def units_digest(sizes: Mapping[str, int]) -> str:
    """Identifies the units by their IDs and their numbers of questions."""
    return hashlib.sha256(json.dumps(sorted(sizes.items()), separators=(",", ":")).encode("utf-8")).hexdigest()


def check_plan(plan: Any) -> None:
    _need(isinstance(plan, dict) and set(plan) == _FIELDS and plan["plan_version"] == PLAN_VERSION, "a plan has exactly the fields %s" % ", ".join(sorted(_FIELDS)))
    names, questions = plan["candidates"], plan["questions"]
    _need(isinstance(names, list) and 1 <= len(names) <= MOST_SETUPS and all(map(_name, [plan["comparator"], *names])), "name the comparator and 1 to %d candidates" % MOST_SETUPS)
    _need(len({plan["comparator"], *names}) == len(names) + 1, "every setup needs a name of its own")
    _need(plan["claim"] in (NO_DAMAGE, EQUIVALENT), "claim is %s or %s" % (NO_DAMAGE, EQUIVALENT))
    _need(_fraction(plan["margin"], 0.25) and _fraction(plan["alpha"], 0.2) and _fraction(plan["expected_spread"], 1), "margin goes up to 0.25, alpha to 0.2 and expected_spread to 1")
    _need(isinstance(questions, dict) and set(questions) == {*_QUESTIONS, "from", "pool_size", "count", "units", "largest_unit", "units_sha256"},
          "questions needs drawn, unit, grades, from, pool_size, count, units, largest_unit and units_sha256")
    for field, allowed in _QUESTIONS.items():
        _need(questions[field] in allowed, "questions.%s is one of %s" % (field, ", ".join(allowed)))
    _need(_name(questions["from"]), "questions.from says which pool or set the answer is about")
    count, units, largest, pool = (questions[name] for name in ("count", "units", "largest_unit", "pool_size"))
    _need(_whole(count, MOST_QUESTIONS) and _whole(units, count) and _whole(largest, count), "count, units and largest_unit are whole numbers from 1")
    _need(largest + units - 1 <= count <= largest * units, "count, units and largest_unit do not fit together")
    _need(_whole(pool, pool_margin.MOST_POOL) and (pool == count if questions["drawn"] == "fixed_set" else pool >= count), "pool_size is the number of questions drawn from, and count for a fixed set")
    # Without this, which groups were drawn would decide the bound that the test needs before the draw.
    _need(questions["drawn"] == "fixed_set" or count == largest * units, "groups that were drawn from a pool need to be all of one size")
    _need(isinstance(questions["units_sha256"], str) and re.fullmatch("[0-9a-f]{64}", questions["units_sha256"]), "units_sha256 identifies the questions, see units_digest")
    _need(questions["unit"] == "group" or count == units, "if the unit is the question, there are as many units as questions")
    _need(method(plan) == "unit_margin" or 2 * len(names) * exact_margin.PADDING < plan["alpha"] / 2,
          "pool_margin gives no p-value below %g, so with this many candidates and this alpha none could ever show damage or a gain" % exact_margin.PADDING)


def digest(plan: Mapping[str, Any]) -> str:
    """Identifies the plan. Written down before the runs, it shows that the plan did not change. It cannot show when it was made."""
    check_plan(plan)
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def method(plan: Mapping[str, Any]) -> str:
    questions = plan["questions"]
    single = (questions["drawn"], questions["unit"], questions["grades"]) == ("random_sample", "question", "right_or_wrong")
    return "pool_margin" if single else "unit_margin"


def _shape(plan: Mapping[str, Any], name: str, changes: Changes) -> None:
    """Refuses a result that is not what the plan announced."""
    questions, values = plan["questions"], [value for unit in changes.values() for value in unit]
    _need(all(type(value) in (int, float) and abs(value) <= 1 for value in values), "%s has a change that is not a number from -1 to 1" % name)
    if questions["grades"] == "right_or_wrong":
        _need(all(value in (-1, 0, 1) for value in values), "%s has a change that right or wrong answers cannot give" % name)
    sizes = {str(key): len(unit) for key, unit in changes.items()}
    seen = (len(values), len(sizes), max(sizes.values(), default=0))
    _need(seen == tuple(questions[field] for field in ("count", "units", "largest_unit")) and min(sizes.values()) > 0,
          "%s has %d questions in %d units, the largest with %d. That is not what was planned" % (name, *seen))
    _need(units_digest(sizes) == questions["units_sha256"], "%s was asked other questions than planned" % name)


def _p_values(plan: Mapping[str, Any], changes: Changes) -> Dict[str, float]:
    margin = plan["margin"]
    if method(plan) == "pool_margin":
        values = [value for (value,) in changes.values()]
        found = pool_margin.p_values(values.count(1), values.count(-1), len(values), plan["questions"]["pool_size"], margin)
    else:
        found = unit_margin.p_values([(math.fsum(unit), len(unit)) for unit in changes.values()], margin, plan["expected_spread"], plan["questions"]["largest_unit"])
    claim = found[NO_DAMAGE] if plan["claim"] == NO_DAMAGE else max(found[NO_DAMAGE], found["no_gain_beyond_margin"])
    return {plan["claim"]: claim, DAMAGE: found[DAMAGE], GAIN: found[GAIN]}


def _covers(plan: Mapping[str, Any]) -> str:
    questions = plan["questions"]
    if questions["drawn"] == "fixed_set":
        units = "groups" if questions["unit"] == "group" else "questions"
        return "exactly these questions, and no others: %s. It assumes that the %s are independent of each other and that no effect was shared by a whole run." % (questions["from"], units)
    weighted = ", each weighted by its number of questions here" if questions["drawn"] == "stratified_sample" else ""
    return ("what these runs would have shown on the whole pool%s: %s. It assumes that the draw had nothing to do with the answers. "
            "Other runs of the same setups may differ by more." % (weighted, questions["from"]))


def decide(plan: Mapping[str, Any], results: Mapping[str, Optional[Changes]]) -> Dict[str, Any]:
    """One answer for each planned setup. A setup without a usable result is given as None: it stays unresolved and still counts."""
    plan_sha256, names, level = digest(plan), plan["candidates"], plan["alpha"] / 2
    _need(isinstance(results, Mapping) and set(results) == set(names), "give a result, or None, for each planned candidate and for no other")
    for name, changes in results.items():
        if changes is not None:
            _shape(plan, name, changes)
    p: Dict[str, Dict[str, float]] = {}
    for name in names:
        changes = results[name]
        p[name] = {plan["claim"]: 1.0, DAMAGE: 1.0, GAIN: 1.0} if changes is None else _p_values(plan, changes)
    corrected: Dict[str, Dict[str, float]] = {name: {} for name in names}
    for family in ((plan["claim"],), (DAMAGE, GAIN)):  # each at half of alpha
        members = [(name, statement) for name in names for statement in family]
        for (name, statement), value in zip(members, holm_adjusted_p([p[name][statement] for name, statement in members])):
            corrected[name][statement] = value

    def answer(values: Mapping[str, float]) -> str:
        # A gain beyond the margin says more than no damage. Damage and gain exclude each other.
        return next((statement for statement in (DAMAGE, GAIN, plan["claim"]) if values[statement] <= level), UNRESOLVED)
    alone = {name: {**values, DAMAGE: min(1.0, 2 * values[DAMAGE]), GAIN: min(1.0, 2 * values[GAIN])} for name, values in p.items()}
    answers = {name: {"answer": answer(corrected[name]), "p_values": p[name], "p_values_with_holm": corrected[name], "has_result": results[name] is not None,
                      "if_it_were_the_only_setup": answer(alone[name])} for name in names}
    return {"decision_version": DECISION_VERSION, "experimental": True, "plan": dict(plan), "plan_sha256": plan_sha256, "method": method(plan), "answer_is_about": _covers(plan),
            "wrong_at_most": {"any_answer_in_the_list": plan["alpha"], "any_wrong_claim": level, "any_wrong_damage_or_gain": level}, "candidates": answers}
