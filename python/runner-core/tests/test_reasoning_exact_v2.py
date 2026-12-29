"""Independent checks of rendered qualification prompts, keys and parser behavior."""

import own_folders  # noqa: F401 - first, so that no test touches the folders of whoever runs it
import hashlib
import json
import re
import sys
import unittest
from collections import Counter
from itertools import combinations, permutations, product

sys.path.insert(0, "python/runner-core/src")

from infergrade.reasoning_exact_v2 import CORPUS_SHA256, cases, grade


PREFIXES = {
    "canary": (12, "4c1cc87a28cc57408919411897779e313c4686cef9450ae43cdc80d89fac3a1e"),
    "standard": (48, "78142af26616a29965fbbd8f4fb01a6ace9cfaa37010f0be376abd35a11533a9"),
    "gold": (96, "81df6d207c6888403cf39d5b363b9c5d5828c2cb876c86f25ff19607f5842617"),
}


def solve(prompt):
    """Use only rendered facts, with different algorithms from the generators."""
    instruction, body, *choices = prompt.splitlines()
    numbers = [int(n) for n in re.findall(r"[0-9]+", body)]
    if instruction == "Answer only the number.":
        if body.startswith("An account"):
            balance, days, gain, spend, fee = numbers
            for _ in range(days):
                balance += gain
                balance -= spend
            return str(balance - fee)
        total, fiction, poetry, both = numbers
        # Place one readership at each end of a common interval.
        readers = set(range(total))
        union = set(range(fiction)) | set(range(fiction - both, fiction - both + poetry))
        return str(len(readers - union))

    if instruction == "Answer exactly yes or no.":
        if "ferry" in body:
            edges = set(re.findall(r"(\w+)->(\w+)", body))
            stops = set().union(*edges) - {"Bay", "Lake"}
            for count in range(3):
                for via in permutations(stops, count):
                    trip = ("Bay",) + via + ("Lake",)
                    if all(edge in edges for edge in zip(trip, trip[1:])):
                        return "yes"
            return "no"
        slots = [set(range(int(a), int(b))) for a, b in re.findall(r"(\d+):00-(\d+):00", body)]
        if len(slots) != 5:
            raise ValueError("Unrecognized booking prompt")
        for rooms in product(range(2), repeat=len(slots)):
            if all(rooms[a] != rooms[b] or not slots[a] & slots[b] for a, b in combinations(range(5), 2)):
                return "yes"
        return "no"

    labels = {line[3:]: line[0] for line in choices}
    if "cards" in body:
        order = body.split("are ")[1].split(".")[0].split(", ")
        shift, left, right, _, index = numbers
        # Undo the swap and then undo the rotation.
        before_swap = {left: right, right: left}.get(index, index)
        return labels[order[(before_swap - 1 + shift) % 4]]
    facing = {"north": 1j, "east": 1, "south": -1j, "west": -1}
    heading = facing[body.split(".")[0].split()[-1]]
    for turn in body.split("order: ")[1].split(".")[0].split(", "):
        heading *= {"left": 1j, "right": -1j, "around": -1}[turn]
    return labels[next(key for key, vector in facing.items() if vector == heading)]


class ReasoningExactV2Tests(unittest.TestCase):
    def test_frozen_nested_prefixes_and_unique_questions(self):
        full = cases("gold")
        self.assertEqual(CORPUS_SHA256, PREFIXES["gold"][1])
        self.assertEqual(len({row["task_id"] for row in full}), 96)
        self.assertEqual(len({row["prompt"].splitlines()[1] for row in full}), 96)
        for tier, (size, digest) in PREFIXES.items():
            selected = cases(tier)
            self.assertEqual(len(selected), size)
            self.assertEqual(selected, full[:size])
            encoded = json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(hashlib.sha256(encoded).hexdigest(), digest)
        with self.assertRaises(ValueError):
            cases("typo")
        cases("canary")[0]["answer"] = "corrupted"
        self.assertEqual(cases("gold"), full)

    def test_balanced_domains_answer_forms_and_labels_in_every_block(self):
        full = cases("gold")
        for offset in range(0, len(full), 12):
            block = full[offset:offset + 12]
            self.assertEqual(Counter(r["family"] for r in block), {
                "ledger": 2, "survey": 2, "queue": 2, "compass": 2, "bookings": 2, "routes": 2,
            })
            self.assertEqual(Counter(r["answer_type"] for r in block), {"integer": 4, "option": 4, "yes_no": 4})
            self.assertEqual(sorted(r["answer"] for r in block if r["answer_type"] == "option"), list("ABCD"))
            for family in ("bookings", "routes"):
                self.assertEqual(sorted(r["answer"] for r in block if r["family"] == family), ["no", "yes"])
            self.assertEqual(sorted(int(r["answer"]) < 0 for r in block if r["family"] == "ledger"), [False, True])

    def test_option_families_balance_labels_and_source_positions_separately(self):
        full = cases("gold")
        transforms = set()
        factors = {"queue": [], "compass": []}
        for offset in range(0, len(full), 24):
            for row in full[offset:offset + 24]:
                family = row["family"]
                if family not in factors:
                    continue
                _, body, *choices = row["prompt"].splitlines()
                correct = dict(line.split(") ") for line in choices)[row["answer"]]
                if family == "queue":
                    shift, left, right, _, query = map(int, re.findall(r"[0-9]+", body))
                    transforms.add((shift, left, right))
                    order = body.split("are ")[1].split(".")[0].split(", ")
                    factors[family].append((row["answer"], order.index(correct), query, correct))
                else:
                    start = body.split(".")[0].split()[-1]
                    factors[family].append((row["answer"], start, correct))
            # Each 24-case window has one of every label per family.
            for rows in factors.values():
                for column in zip(*rows[-4:]):
                    self.assertEqual(len(set(column)), 4)
        self.assertEqual(len(transforms), 16)
        # No single factor predicts another across the 16 gold items.
        for rows in factors.values():
            for a, b in combinations(zip(*rows), 2):
                self.assertEqual(len(set(zip(a, b))), 16)

    def test_ferry_cases_do_not_signal_answer_by_endpoint_counts(self):
        for case in cases("gold"):
            if case["family"] == "routes":
                edges = re.findall(r"(\w+)->(\w+)", case["prompt"])
                self.assertFalse(any(a == "Bay" and (b, "Lake") in edges for a, b in edges))
                self.assertEqual(len(set(edges)), 10)
                self.assertNotIn(("Bay", "Lake"), edges)
                self.assertEqual(sum(a == "Bay" for a, b in edges), 2)
                self.assertEqual(sum(b == "Lake" for a, b in edges), 1)
                self.assertEqual(len({a for a, b in edges}), 5)
                self.assertEqual(len({b for a, b in edges}), 5)

    def test_booking_starts_are_distinct_for_both_answers(self):
        for case in cases("gold"):
            if case["family"] == "bookings":
                self.assertEqual(len(set(re.findall(r"(\d+):00-", case["prompt"]))), 5)

    def test_all_rendered_prompts_match_independent_oracles(self):
        for index, row in enumerate(cases("gold"), 1):
            with self.subTest(task_id=row["task_id"]):
                self.assertEqual(row["task_id"], f"reasoning_exact_v2/{index:03d}")
                self.assertEqual(set(row), {"task_id", "family", "prompt", "answer", "answer_type"})
                self.assertEqual(solve(row["prompt"]), row["answer"])
                self.assertEqual(grade(row, row["answer"]), "correct")
                self.assertNotIn(row["task_id"], row["prompt"])
                if row["answer_type"] == "integer":
                    self.assertNotIn(row["answer"].lstrip("-"), re.findall(r"[0-9]+", row["prompt"]))
                elif row["answer_type"] == "option":
                    options = row["prompt"].splitlines()[2:]
                    self.assertEqual([option[:3] for option in options], ["A) ", "B) ", "C) ", "D) "])
                    self.assertEqual(len({option[3:] for option in options}), 4)

    def test_grading_preserves_sign_and_rejects_ambiguous_or_noncanonical_text(self):
        for kind, answer, valid, wrong, malformed in (
            ("integer", "7", " 7\n", "-7", ["+7", "07", "7.", "7.0", "７", "7 or -7", "Answer: -7"]),
            ("integer", "-7", "-7", "7", ["−7", "-07", "- 7", "-7 credits"]),
            ("integer", "0", "0", "1", ["-0", "+0", "00"]),
            ("option", "B", "b", "C", ["B)", "E", "B or C", "B.", "option B"]),
            ("yes_no", "yes", "YES", "no", ["yes.", "y", "yes no", "yeſ", "not yes"]),
        ):
            case = {"answer_type": kind, "answer": answer}
            self.assertEqual(grade(case, valid), "correct")
            self.assertEqual(grade(case, wrong), "incorrect")
            for text in malformed + [None, 7, "", " ", answer + "\n" + answer, "Answer: " + answer]:
                with self.subTest(kind=kind, text=text):
                    self.assertEqual(grade(case, text), "invalid")


if __name__ == "__main__":
    unittest.main()
