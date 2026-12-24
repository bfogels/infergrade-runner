"""Long conversations for the public benchmark lane: does each one fit, and was it read whole?

OpenAI's MRCR hides 2, 4 or 8 answers to the same request in one long chat and asks for one of them.
EvalScope sends the chat and grades the reply: there is no prompt, parser or scorer here. See docs/mrcr.md.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

BENCHMARK = "openai_mrcr"
# Token counts differ between models, but none reads English in much fewer tokens than o200k_base.
READ_AT_LEAST = 0.75


def room_problem(panel: Mapping[str, Any], reply: int, context: Any, longest: Optional[int] = None) -> Optional[str]:
    """Why this setup cannot be asked at this length. That is no result, and never a score of 0.

    `longest` is the longest conversation as the model's own server counts it. Before a server runs, only
    the count with o200k_base is known. The first MRCR panel records no lengths and is left as it was.
    """
    if panel["benchmark"] != BENCHMARK or "prompt_tokens" not in panel or type(context) is not int:
        return None
    tokens, counted = (max(panel["prompt_tokens"]), "with o200k_base") if longest is None else (longest, "by this model's own tokenizer")
    if context >= tokens + reply:
        return None
    return "%s does not fit: its longest conversation has %d tokens, counted %s, and a reply may take %d, so server.context_tokens must be at least %d and is %d" % (
        panel["panel_id"], tokens, counted, reply, tokens + reply, context)


def run_problem(reply: int, panel: Mapping[str, Any], items: Sequence[Mapping[str, Any]]) -> Optional[str]:
    """Why an MRCR run gets no score although the replies are there."""
    if panel["benchmark"] != BENCHMARK:
        return None
    for item, expected in zip(items, panel.get("prompt_tokens", ())):
        if not item.get("model_reply"):
            continue
        if item["input_tokens"] is None or item["input_tokens"] < READ_AT_LEAST * expected:
            return "server_did_not_show_that_it_read_a_whole_conversation"
        if item["finish_reason"] == "max_tokens" and (item["output_tokens"] or 0) < reply:  # also if the server gave no length
            return "context_was_full_before_a_reply_ended"
    return None
