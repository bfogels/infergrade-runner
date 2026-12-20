"""Experimental: long documents for the endpoint performance lane, one workload per context window.

Whole public contracts from CUAD, with the dataset's own questions and its annotators' answers.
Nothing is cut, shortened or written by us. The only addition is the random mark in front, as in
the lane's other document workload. Nothing is graded. See docs/endpoint_performance.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping

from . import public_harness as lane

SOURCE = "cuad"
# The window each one is made for. The requests fill most of it and leave room for a reply.
WINDOWS = {"contract-chat-30-4k-v1": 4096, "contract-chat-30-4k-v2": 4096, "contract-chat-30-8k-v1": 8192, "contract-chat-30-16k-v1": 16384, "contract-chat-30-32k-v1": 32768}
REPLY_TOKENS = 512
# Tokens to keep for the longest request. That is 11 to 20% more than the o200k_base count in the workload file, because models count differently.
ROOM = {name: window - REPLY_TOKENS for name, window in WINDOWS.items()}


def read(home: Path, workload: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The chosen contracts by title, from the prepared copy of the pinned file."""
    path = home / "scorers" / SOURCE / workload["file"]
    fetch = "run `infergrade public-benchmark prepare --harness aiperf --data %s`" % SOURCE
    if not path.is_file():
        raise lane.HarnessError("the contracts are not here yet; " + fetch)
    if lane._sha256_file(path) != workload["file_sha256"]:
        raise lane.HarnessError("the contracts are damaged; " + fetch)
    wanted = {contract["title"] for contract in workload["contracts"]}
    return {entry["title"]: entry["paragraphs"][0] for entry in lane._load(path)["data"] if entry["title"] in wanted}


def conversations(workload: Mapping[str, Any], contracts: Mapping[str, Mapping[str, Any]], count: int, salt: str) -> List[List[List[Dict[str, str]]]]:
    """Three message lists per conversation: a question about a contract, a follow-up on it, and a question about another contract.

    The mark is the same for a first question and its follow-up, and new for the other contract. The other
    contract is always that of the next conversation in the file, however many conversations a run has.
    """
    chosen = workload["contracts"]

    def ask(contract: Mapping[str, Any], place: int) -> Dict[str, Any]:
        title = contract["title"]
        return next(question for question in contracts[title]["qas"] if question["id"] == "%s__%s" % (title, contract["categories"][place]))

    def opening(contract: Mapping[str, Any], place: int, number: int, kind: str) -> Dict[str, str]:
        mark = lane._digest([salt, number, kind])[:16]
        return {"role": "user", "content": "\n\n".join([mark, contracts[contract["title"]]["context"], ask(contract, place)["question"]])}

    found = []
    for number, contract in enumerate(chosen[:count]):
        first = [opening(contract, 0, number, "same")]
        answer = "\n".join(part["text"] for part in ask(contract, 0)["answers"])
        follow_up = [*first, {"role": "assistant", "content": answer}, {"role": "user", "content": ask(contract, 1)["question"]}]
        found.append([first, follow_up, [opening(chosen[(number + 1) % len(chosen)], 2, number, "new")]])
    return found
