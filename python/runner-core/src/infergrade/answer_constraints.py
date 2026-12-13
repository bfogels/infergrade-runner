"""Deterministic answer requests. A receipt records a request, not enforcement."""
from typing import Any, Dict, Optional, Tuple

from infergrade.benchmark_catalog import REASONING_EXACT_ANSWER_GENERATION_CONSTRAINT_ID
from infergrade.utils import stable_hash

RAW_CONSTRAINT_PROTOCOL = "llama_cpp_raw_completion_grammar_v1"
MMLU = ("mmlu_choice_a_j_grammar_v1", "root ::= [A-J]")
GPQA = ("gpqa_choice_a_d_grammar_v1", "root ::= [A-D]")
_EXACT = {
    "Answer exactly yes or no.": (
        "reasoning_exact_yes_no_grammar_v1", 'root ::= "yes" | "no" | "Yes" | "No" | "YES" | "NO"'
    ),
    "Answer only the number.": ("reasoning_exact_number_grammar_v1", 'root ::= "-"? [0-9]+'),
    "Answer only the option letter.": ("reasoning_exact_option_grammar_v1", "root ::= [A-Za-z]"),
}
_CHOICE = {
    "mmlu_pro_reference_v1": ("Answer the following multiple-choice question.", MMLU),
    "gpqa_diamond_reference_v1": ("Answer the following expert multiple-choice question.", GPQA),
}
RAW_CONSTRAINED_CHECKS = frozenset((*_CHOICE, "reasoning_exact_answer_v1"))


def exact_constraint(prompt: str) -> Optional[Tuple[str, str]]:
    header, newline, _ = prompt.partition("\n")
    return _EXACT.get(header) if newline else None


def raw_constraint(benchmark_id: str, prompt: str) -> Tuple[str, str]:
    """Select by the declared benchmark and template, never by text inside a question."""
    if benchmark_id == "reasoning_exact_answer_v1":
        constraint = exact_constraint(prompt)
        if constraint:
            return constraint
    elif benchmark_id in _CHOICE:
        prefix, constraint = _CHOICE[benchmark_id]
        if prompt.startswith(prefix) and prompt.rstrip().endswith("Final answer letter:"):
            return constraint
    raise ValueError("No answer grammar matches the declared benchmark and prompt template.")


def constraint_protocol_id(constraint_id: str) -> str:
    if constraint_id.startswith("reasoning_exact_"):
        return REASONING_EXACT_ANSWER_GENERATION_CONSTRAINT_ID
    return constraint_id


def constraint_fields(constraint: Tuple[str, str]) -> Dict[str, Any]:
    constraint_id, grammar = constraint
    return {
        "generation_constraint_id": constraint_id,
        "generation_constraint_receipt": {
            "constraint_protocol_id": constraint_protocol_id(constraint_id),
            "constraint_id": constraint_id,
            "grammar_sha256": stable_hash(grammar, length=64),
            "enforcement_state": "requested_unverified",
        },
    }
