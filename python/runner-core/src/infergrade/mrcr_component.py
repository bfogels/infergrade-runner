"""MRCR in the component workflow, one bin of OpenAI's dataset at a time. No queue, publication or index admission.

The draft rules do not say yet which lengths and needle counts count: open question `mrcr_panel`. So every pinned bin can
be planned and read back, none is called the component's own, and nothing here combines bins. See runtime/public_harness/mrcr/README.md.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional

from . import public_harness as lane, public_harness_evidence as evidence, public_harness_mrcr as mrcr
from .process_locks import file_lock


def is_bin(panel: Mapping[str, Any]) -> bool:
    """The first MRCR panel, 12 items with 2 needles, names no bin. It stays a screen outside this workflow."""
    return panel["benchmark"] == mrcr.BENCHMARK and "needles" in panel


def panels() -> List[str]:
    return [name for name, panel in lane.list_panels().items() if is_bin(panel)]


def handles(panel_id: Optional[str]) -> bool:
    return bool(panel_id) and (lane._resources() / "panels" / (panel_id + ".json")).is_file() and is_bin(lane.load_panel(panel_id))


def plan(panel_id: str) -> Dict[str, Any]:
    panel = lane.load_panel(panel_id)
    harness = lane.harness_pins(lane.load_pins(), panel["harness"])
    return dict(status="plan_only", panel=panel_id, panel_sha256=lane._digest(panel), benchmark=panel["benchmark"],
                items=len(panel["item_ids"]), protocol="reference_v1", task=panel["dataset"]["published_as"],
                harness={p["name"]: p["version"] for p in harness["packages"]}, screen="first_of" in panel, score="mean",
                needles=panel["needles"], tokens=panel["tokens"], bin_items=panel["bin_items"], longest_prompt_tokens=max(panel["prompt_tokens"]))


def _shape(definition: Mapping[str, Any], state: str, identity: Mapping[str, Any], **known: Any) -> Dict[str, Any]:
    """The fields of every result. A score is a mean from 0 to 1, never a count of right answers, and only a verified run has one."""
    return dict(dict(version=1, scope="pilot_only", state=state, plan_sha256=lane._digest(definition), answered=0, mean_score=None, cut_off=None,
                     regrade="none", seconds_charged=0, context_tokens=identity["server"]["context_tokens"], input_tokens=None,
                     reply_limit=identity["limits"]["output_tokens_per_item"], seed=identity["generation"]["seed"],
                     model_sha256=identity["model"]["sha256"]), **known)


def _open(definition: Mapping[str, Any], state: str, identity: Mapping[str, Any], **known: Any) -> Dict[str, Any]:
    """The same, and what is known of a run without a score."""
    return _shape(definition, state, identity, **dict(dict(attempts=0, stopped_by=None, wall_seconds=identity["limits"]["wall_seconds"], needs_context_tokens=None), **known))


def check(path: Path, definition: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Would `run` take this request file for this plan? None if so. Starts nothing and opens no model."""
    request = lane.validate_request(lane._load(path))
    if (request["panel"], request["protocol"], request["server"]["mode"]) != (definition["panel"], definition["protocol"], "managed") or "sha256" not in request["model"]:
        raise lane.HarnessError("the request is not for this plan")
    reply = request["limits"]["output_tokens_per_item"]
    problem = mrcr.room_problem(lane.load_panel(definition["panel"]), reply, request["server"]["context_tokens"])
    if not problem:
        return None
    code, needs = mrcr.misfit(problem)
    return _open(definition, "does_not_fit", {**request, "generation": lane.generation_config(request)}, stopped_by=code, needs_context_tokens=needs)


def _held(folder: Path) -> bool:
    if not (folder / ".lock").is_file():
        return False
    try:
        with file_lock(folder / ".lock", shared=True, blocking=False):
            return False
    except RuntimeError:
        return True


def _verified(folder: Path, definition: Mapping[str, Any]) -> Dict[str, Any]:
    from . import public_harness_compare as compare
    report, _ = compare.load_with_parity(folder)
    identity, items = report["identity"], report["items"]
    problem = lane._record_problem(folder, report, lane.load_panel(definition["panel"])) or evidence.generation_problem(report["attempts"], items, many_replies=False)
    if problem or len(items) != definition["items"]:
        raise lane.HarnessError(problem or "not a whole run")
    read = [item["input_tokens"] for item in items if item["input_tokens"] is not None]
    return _shape(definition, "complete", identity, answered=len(items), mean_score=report["summary"]["scores"]["mrcr_score"]["mean"],
                  cut_off=sum(item["hit_token_cap"] for item in items), regrade="harness_only", input_tokens=[min(read), max(read)] if read else None,
                  seconds_charged=math.ceil(math.fsum(compare._attempt_times(report))))


def result(folder: Path, definition: Mapping[str, Any]) -> Dict[str, Any]:
    """What a run of this plan came to. Reads only. The words are those of the other components, and `does_not_fit` is MRCR's own."""
    record, pins = lane._load(folder / "run.json"), lane.harness_pins(lane.load_pins(), "evalscope")
    identity, attempts = record["identity"], record["attempts"]
    ran = identity["harness"]
    if ((identity["protocol"], identity["panel_id"], identity["panel_sha256"], identity["server"]["mode"])
            != (definition["protocol"], definition["panel"], definition["panel_sha256"], "managed")
            or (ran["name"], ran["lock_sha256"], {p["name"]: p["version"] for p in ran["packages"]}) != (pins["name"], pins["lock_sha256"], definition["harness"])
            or not lane._SHA256.fullmatch(identity["model"].get("sha256") or "") or lane.kv_cache.FIELD in identity["server"]):  # no field here would show its types
        raise lane.HarnessError("not the requested reference panel")
    outcome = attempts[-1]["outcome"]
    answered = lane.progress(folder / "private/harness", identity["model"]["label"], lane.load_panel(definition["panel"]))[0]
    known = dict(answered=answered, attempts=len(attempts), seconds_charged=math.ceil(math.fsum(attempt["wall_seconds"] for attempt in attempts)))
    if outcome == "running" and _held(folder):
        return _open(definition, "running", identity, **known)
    if record["state"] != "complete":
        cannot = mrcr.misfit(outcome) if not answered else None
        if cannot:
            return _open(definition, "does_not_fit", identity, stopped_by=cannot[0], needs_context_tokens=cannot[1], **known)
        # A Runner that was killed leaves its last word, "running", or "finished" if it had no time to record the end.
        # Other words are codes, except a refusal, which can hold paths.
        code = "killed" if outcome in ("running", "finished") else outcome if re.fullmatch("[a-z_]{1,80}", outcome) else "refused_before_the_first_question"
        return _open(definition, "incomplete", identity, stopped_by=code, **known)
    if any(item["inline_think_tag"] for item in lane._load(folder / "report.json")["items"]):
        # EvalScope takes out one closed <think> block. What is left, a block without its first or last tag, stands before
        # the code, and such a reply gets 0. That would show a server's setting as a weak model.
        return _open(definition, "refused", identity, regrade="unresolved", stopped_by="thinking_left_in_replies", **known)
    if not (folder / "rescore.json").is_file():
        return _open(definition, "incomplete", identity, regrade="pending", **known)
    try:
        return _verified(folder, definition)
    except (lane.HarnessError, KeyError, TypeError):
        again, report = lane._load(folder / "rescore.json"), lane._load(folder / "report.json")
        differs = again.get("harness_regrade_identical") is False and again.get("report_sha256") == lane._digest(report)
        return _open(definition, "refused", identity, regrade="disagreed" if differs else "unresolved", **known)


def bundle(args) -> Dict[str, Any]:
    request = getattr(args, "request_file", None)
    if args.advance or args.setups or args.packet_a or (request and args.output):
        raise lane.HarnessError("no admission")
    definition = plan(args.panel)
    return {"plan": definition, "result": check(request, definition) if request else result(args.output, definition) if args.output else None}
