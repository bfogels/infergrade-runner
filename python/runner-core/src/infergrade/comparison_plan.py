"""Several setups against one, with everything that matters fixed before the results are seen. Experimental, and no verdict uses it.

A plan names the setups, the margin, the claim, the unit and how the questions were chosen. Each setup then gets one answer:
the planned claim, "damage beyond the margin", or "unresolved". The chance that any answer in the whole list is wrong is at most
`alpha`: half for the claim and half for damage, each with Holm's correction over all planned setups. That needs no assumption
about how the setups' results are related. It does need what the plan states about the questions.

How the questions were chosen decides what the answer is about and which test may be used:

| `drawn` | The answer is about | Test |
|---|---|---|
| random_sample | the pool that the questions or groups were drawn from | exact_margin for right or wrong answers to single questions from a pool of at least ten times as many, else unit_margin |
| stratified_sample | the pools, each weighted by its number of questions here | unit_margin |
| fixed_set | exactly these questions | unit_margin |
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import exact_margin, unit_margin
from .paired_analysis import holm_adjusted_p

PLAN_VERSION = "infergrade.comparison_plan.experimental_v1"
DECISION_VERSION = "infergrade.comparison_plan_decision.experimental_v1"
NO_DAMAGE, DAMAGE, EQUIVALENT, UNRESOLVED = "no_damage_beyond_margin", "damage_beyond_margin", "equivalent_within_margin", "unresolved"
_QUESTIONS = {"drawn": ("random_sample", "stratified_sample", "fixed_set"), "unit": ("question", "group"), "grades": ("right_or_wrong", "fractions")}
_FIELDS = {"plan_version", "comparator", "candidates", "claim", "margin", "alpha", "expected_spread", "questions"}
MOST_SETUPS, MOST_QUESTIONS = 100, 100_000
# A sample that takes much of its pool behaves like a fixed set. exact_margin was wrong in up to 3.5% of cases for a whole pool and 2.5% from twice the panel on.
POOL_FACTOR = 10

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


def check_plan(plan: Any) -> None:
    _need(isinstance(plan, dict) and set(plan) == _FIELDS and plan["plan_version"] == PLAN_VERSION, "a plan has exactly the fields %s" % ", ".join(sorted(_FIELDS)))
    names, questions = plan["candidates"], plan["questions"]
    _need(isinstance(names, list) and 1 <= len(names) <= MOST_SETUPS and all(map(_name, [plan["comparator"], *names])), "name the comparator and 1 to %d candidates" % MOST_SETUPS)
    _need(len({plan["comparator"], *names}) == len(names) + 1, "every setup needs a name of its own")
    _need(plan["claim"] in (NO_DAMAGE, EQUIVALENT), "claim is %s or %s" % (NO_DAMAGE, EQUIVALENT))
    _need(_fraction(plan["margin"], 0.25) and _fraction(plan["alpha"], 0.2) and _fraction(plan["expected_spread"], 1), "margin goes up to 0.25, alpha to 0.2 and expected_spread to 1")
    _need(isinstance(questions, dict) and set(questions) == {*_QUESTIONS, "from", "pool_size", "count", "units", "largest_unit"}, "questions needs drawn, unit, grades, from, pool_size, count, units and largest_unit")
    for field, allowed in _QUESTIONS.items():
        _need(questions[field] in allowed, "questions.%s is one of %s" % (field, ", ".join(allowed)))
    _need(_name(questions["from"]), "questions.from says which pool or set the answer is about")
    count, units, largest, pool = (questions[name] for name in ("count", "units", "largest_unit", "pool_size"))
    _need(_whole(count, MOST_QUESTIONS) and _whole(units, count) and _whole(largest, count), "count, units and largest_unit are whole numbers from 1")
    _need(largest + units - 1 <= count <= largest * units, "count, units and largest_unit do not fit together")
    known = type(pool) is int
    _need(known and pool == count if questions["drawn"] == "fixed_set" else pool is None or known and pool >= count, "pool_size is the number of questions drawn from: count for a fixed set, null if there is no limit")
    _need(questions["unit"] == "group" or count == units, "if the unit is the question, there are as many units as questions")
    _need(method(plan) == "unit_margin" or len(names) * exact_margin.PADDING < plan["alpha"] / 2,
          "exact_margin gives no p-value below %g, so with this many candidates and this alpha none could ever get an answer" % exact_margin.PADDING)


def digest(plan: Mapping[str, Any]) -> str:
    """Identifies the plan. Written down before the runs, it shows that the plan did not change. It cannot show when it was made."""
    check_plan(plan)
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def method(plan: Mapping[str, Any]) -> str:
    questions = plan["questions"]
    single = (questions["drawn"], questions["unit"], questions["grades"]) == ("random_sample", "question", "right_or_wrong")
    return "exact_margin" if single and (questions["pool_size"] is None or questions["pool_size"] >= POOL_FACTOR * questions["count"]) else "unit_margin"


def _shape(plan: Mapping[str, Any], name: str, changes: Changes) -> Dict[str, int]:
    """The size of each unit, if the result is what the plan announced."""
    questions, values = plan["questions"], [value for unit in changes.values() for value in unit]
    _need(all(type(value) in (int, float) and abs(value) <= 1 for value in values), "%s has a change that is not a number from -1 to 1" % name)
    if questions["grades"] == "right_or_wrong":
        _need(all(value in (-1, 0, 1) for value in values), "%s has a change that right or wrong answers cannot give" % name)
    sizes = {str(key): len(unit) for key, unit in changes.items()}
    seen = (len(values), len(sizes), max(sizes.values(), default=0))
    _need(seen == tuple(questions[field] for field in ("count", "units", "largest_unit")) and min(sizes.values()) > 0,
          "%s has %d questions in %d units, the largest with %d. That is not what was planned" % (name, *seen))
    return sizes


def _p_values(plan: Mapping[str, Any], changes: Changes) -> Dict[str, float]:
    margin = plan["margin"]
    if method(plan) == "exact_margin":
        values = [value for (value,) in changes.values()]
        # An answer that today's interval does not give is not given here either.
        checked = exact_margin.checked_verdict(values.count(1), values.count(-1), len(values), margin, plan["alpha"])["p_values"]
        found = {name: 1.0 if p is None else p for name, p in checked.items()}
    else:
        found = unit_margin.p_values([(math.fsum(unit), len(unit)) for unit in changes.values()], margin, plan["expected_spread"], plan["questions"]["largest_unit"])
    claim = found[NO_DAMAGE] if plan["claim"] == NO_DAMAGE else max(found[NO_DAMAGE], found["no_gain_beyond_margin"])
    return {plan["claim"]: claim, DAMAGE: found[DAMAGE]}


def _covers(plan: Mapping[str, Any]) -> str:
    questions = plan["questions"]
    about = {"random_sample": "the pool these questions were drawn from", "stratified_sample": "the pools these questions were drawn from, each weighted by its number of questions here",
             "fixed_set": "exactly these questions, and no others"}[questions["drawn"]]
    return "%s: %s. It assumes that the %s are independent of each other and that no effect was shared by a whole run." % (about, questions["from"], "groups" if questions["unit"] == "group" else "questions")


def decide(plan: Mapping[str, Any], results: Mapping[str, Optional[Changes]]) -> Dict[str, Any]:
    """One answer for each planned setup. A setup without a usable result is given as None: it stays unresolved and still counts."""
    plan_sha256, names, level = digest(plan), plan["candidates"], plan["alpha"] / 2
    _need(isinstance(results, Mapping) and set(results) == set(names), "give a result, or None, for each planned candidate and for no other")
    shapes = [_shape(plan, name, changes) for name, changes in results.items() if changes is not None]
    _need(all(shape == shapes[0] for shape in shapes), "the candidates were not all asked the same questions")
    p: Dict[str, Dict[str, float]] = {}
    for name in names:
        changes = results[name]
        p[name] = {plan["claim"]: 1.0, DAMAGE: 1.0} if changes is None else _p_values(plan, changes)
    holm: Dict[str, List[float]] = {statement: holm_adjusted_p([p[name][statement] for name in names]) for statement in (plan["claim"], DAMAGE)}

    def answer(values: Mapping[str, float]) -> str:
        return next((statement for statement, value in values.items() if value <= level), UNRESOLVED)
    answers = {}
    for place, name in enumerate(names):
        corrected = {statement: values[place] for statement, values in holm.items()}
        answers[name] = {"answer": answer(corrected), "p_values": p[name], "p_values_with_holm": corrected, "has_result": results[name] is not None,
                         "if_it_were_the_only_setup": answer(p[name])}
    return {"decision_version": DECISION_VERSION, "experimental": True, "plan": dict(plan), "plan_sha256": plan_sha256, "method": method(plan), "answer_is_about": _covers(plan),
            "wrong_at_most": {"any_answer_in_the_list": plan["alpha"], "any_wrong_claim": level, "any_wrong_damage": level}, "candidates": answers}
