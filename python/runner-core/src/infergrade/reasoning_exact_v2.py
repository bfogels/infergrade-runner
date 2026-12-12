"""Offline qualification fixtures only. No headline score or execution registration.

Each block contains two cases per family. Prefixes overlap by design, so
comparisons across tiers are not independent replications. Treat the frozen
prompts as public, not as a contamination-resistant holdout.
"""

import hashlib
import json
import re
from functools import lru_cache
from itertools import permutations


_COUNTS = {"canary": 12, "standard": 48, "gold": 96}
_INSTRUCTIONS = {
    "integer": "Answer only the number.",
    "option": "Answer only the option letter.",
    "yes_no": "Answer exactly yes or no.",
}
_PATTERNS = {
    "integer": r"0|-?[1-9][0-9]*",
    "option": r"[A-Da-d]",
    "yes_no": r"yes|no",
}
CORPUS_SHA256 = "81df6d207c6888403cf39d5b363b9c5d5828c2cb876c86f25ff19607f5842617"


def grade(case, text):
    """Parse the entire response by type before consulting the answer key."""
    if not isinstance(text, str):
        return "invalid"
    value = text.strip(" \t\r\n")
    if not re.fullmatch(_PATTERNS[case["answer_type"]], value, re.ASCII | re.IGNORECASE):
        return "invalid"
    return "correct" if value.lower() == case["answer"].lower() else "incorrect"


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ordered(seed, values):
    # Hash ordering avoids a dependency on the interpreter's sampling algorithms.
    return sorted(values, key=lambda value: _digest(["reasoning_exact_v2", seed, value]))


def _ledger(seed):
    opening, credit, debit, fee, count = _ordered(seed, range(3, 24))[:5]
    days = 2 + count % 5
    end = opening + days * (credit - debit) - fee
    if not end or str(abs(end)) in {str(i) for i in (opening, credit, debit, days, fee)}:
        return None
    return (
        f"An account starts at {opening} credits. Each day for {days} days it gains {credit} "
        f"and spends {debit}. Then a single fee of {fee} is deducted. Negative balances "
        "are allowed. What is the final balance?",
        str(end),
    )


def _survey(seed):
    first, second, both, neither = _ordered(seed, range(5, 40))[:4]
    total = first + second + both + neither
    if neither in (first + both, second + both):
        return None
    return (
        f"Of {total} readers, {first + both} read fiction, {second + both} read poetry, "
        f"and {both} read both. Each genre count includes those who read both. "
        "How many read neither?",
        str(neither),
    )


def _routes(seed):
    towns = ["Bay", "Hill", "Dock", "Glen", "Mill", "Lake"]
    edges = _ordered(seed, permutations(towns, 2))[:10]
    if ("Bay", "Lake") in edges or ("Lake", "Bay") in edges:
        return None
    if sum(a == "Bay" for a, _ in edges) != 2 or sum(b == "Lake" for _, b in edges) != 1:
        return None
    if len({a for a, _ in edges}) != 5 or len({b for _, b in edges}) != 5:
        return None
    if any(a == "Bay" and (b, "Lake") in edges for a, b in edges):
        return None  # Require all three legs for every positive instance.
    reachable = {"Bay"}
    for _ in range(3):
        reachable.update({b for a, b in edges if a in reachable})
    routes = ", ".join(f"{a}->{b}" for a, b in edges)
    return (
        f"Only these directed ferry legs are available: {routes}. Each arrow is one leg. "
        "Can you get from Bay to Lake using at most three legs?",
        "yes" if "Lake" in reachable else "no",
    )


def _bookings(seed):
    slots = [(a, b) for a in range(8, 17) for b in range(a + 1, min(a + 5, 19))]
    requests = _ordered(seed, slots)[:5]
    if len({a for a, _ in requests}) != 5:
        return None  # Repeated start times must not give away a conflict.
    events = sorted((hour, change) for a, b in requests for hour, change in ((a, 1), (b, -1)))
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    if peak not in (2, 3):
        return None
    hours = ", ".join(f"{a}:00-{b}:00" for a, b in requests)
    return (
        f"Five bookings on the same day request these times: {hours}. Each needs one room. "
        "A room may be reused immediately when a booking ends. Can two identical rooms "
        "accommodate all five bookings without overlap in either room?",
        "yes" if peak == 2 else "no",
    )


def _option(seed, question, choices, correct):
    options = list(zip("ABCD", _ordered(seed, choices)))
    label = next(key for key, value in options if value == correct)
    return question + "\n" + "\n".join(f"{key}) {value}" for key, value in options), label


# Three permutations of 0..3 whose pairwise XORs are also permutations.
# Crossing each with the answer label balances all pairs of these factors.
_QUERY = (0, 1, 2, 3)
_ORIGIN = (0, 2, 3, 1)
_CARD = (0, 3, 1, 2)


def _queue(seed, window, label, transforms):
    names = ["Fern", "Pine", "Oak", "Ash"]
    # Cross every original position with every queried position once. The
    # rotation and swap are sampled independently of the position queried.
    original = (2, 0, 3, 1)[label ^ _ORIGIN[window]]
    position = (1, 3, 2, 0)[label ^ _QUERY[window]]
    shift = _ordered(seed + "/shift", (1, 2, 3))[0]
    left, right = sorted(_ordered(seed + "/swap", range(4))[:2])
    if (shift, left, right) in transforms:
        return None
    order = _ordered(seed, names)
    final = order[shift:] + order[:shift]
    final[left], final[right] = final[right], final[left]
    if final[position] != order[original] or final[position] != names[(3, 2, 0, 1)[label ^ _CARD[window]]]:
        return None
    result = _option(
        seed + "/options",
        f"Four cards from front to back are {', '.join(order)}. Move the first {shift} "
        f"to the back as a group without reversing them. Then swap positions {left + 1} and {right + 1}. "
        f"Count from 1 at the front after each change. Which card is now in position {position + 1}?",
        order,
        final[position],
    )
    if result[1] == "ABCD"[label]:
        transforms.add((shift, left, right))
    return result


def _compass(seed, window, label):
    directions = ["north", "east", "south", "west"]
    initial = label ^ _CARD[window]
    start = directions[initial]
    turns = [_ordered(f"{seed}/{i}", ["left", "right", "around"])[0] for i in range(5)]
    if len(set(turns)) < 2:
        return None
    offset = sum({"left": -1, "right": 1, "around": 2}[turn] for turn in turns)
    # Every starting heading is paired with every ending heading once.
    if (initial + offset) % 4 != (2, 0, 3, 1)[label ^ _ORIGIN[window]]:
        return None
    return _option(
        seed + "/options",
        f"You face {start}. Turn in this order: {', '.join(turns)}. Left and right mean "
        "quarter-turns and around means a half-turn. Which way do you face now?",
        directions,
        directions[(directions.index(start) + offset) % 4],
    )


@lru_cache(maxsize=1)
def _corpus():
    rows = []
    seen = set()
    transforms = set()
    for block in range(8):
        batch = []
        window, half = divmod(block, 2)
        letters = _ordered(f"letters/{window}", "ABCD")
        if half:
            letters = letters[2:] + letters[:2]
        for family, generator, kind, targets in (
            ("ledger", _ledger, "integer", ("negative", "positive")),
            ("survey", _survey, "integer", (None, None)),
            ("routes", _routes, "yes_no", ("yes", "no")),
            ("bookings", _bookings, "yes_no", ("yes", "no")),
            ("queue", _queue, "option", letters[:2]),
            ("compass", _compass, "option", letters[2:]),
        ):
            for index, target in enumerate(targets):
                for attempt in range(1024):
                    seed = f"{family}/{block}/{index}/{attempt}"
                    if generator is _queue:
                        case = generator(seed, window, "ABCD".index(target), transforms)
                    elif generator is _compass:
                        case = generator(seed, window, "ABCD".index(target))
                    else:
                        case = generator(seed)
                    if case is None:
                        continue
                    question, answer = case
                    label = answer
                    if generator is _ledger:
                        label = "negative" if int(answer) < 0 else "positive"
                    if question in seen or (target and target != label):
                        continue
                    seen.add(question)
                    batch.append({
                        "family": family,
                        "prompt": _INSTRUCTIONS[kind] + "\n" + question,
                        "answer_type": kind,
                        "answer": answer,
                    })
                    break
                else:
                    raise ValueError("Could not satisfy the exact-answer fixture balance")
        # Order by prompt alone. IDs and prompt order carry no answer key.
        for row in sorted(batch, key=lambda case: _digest(case["prompt"])):
            rows.append(dict(row, task_id=f"reasoning_exact_v2/{len(rows) + 1:03d}"))
    if _digest(rows) != CORPUS_SHA256:
        raise ValueError("Exact-answer fixture differs from its frozen digest")
    return rows


def cases(tier):
    """Return a fresh, ordered prefix of the frozen fixture."""
    if tier not in _COUNTS:
        raise ValueError("Unknown exact-answer tier")
    return [dict(row) for row in _corpus()[:_COUNTS[tier]]]
