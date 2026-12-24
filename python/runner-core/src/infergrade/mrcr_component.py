"""MRCR in the component workflow, one bin of OpenAI's dataset at a time. No queue, publication or index admission.

The draft rules do not say yet which lengths and needle counts count: open question `mrcr_panel`. So every pinned bin can
be planned and read back, none is called the component's own, and nothing here combines bins. See docs/mrcr.md.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

from . import public_harness as lane, public_harness_mrcr as mrcr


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


def result(folder, definition: Mapping[str, Any]) -> Dict[str, Any]:
    """Consume only a complete managed run and its offline regrade. A score here is a mean from 0 to 1, never a count of right answers."""
    from . import public_harness_compare as compare
    report, _ = compare.load_with_parity(folder)
    identity, items, pins = report["identity"], report["items"], lane.harness_pins(lane.load_pins(), "evalscope")
    ran = identity["harness"]
    if (report["evidence_tier"] != "managed_local_run" or identity["protocol"] != definition["protocol"]
            or (identity["panel_id"], identity["panel_sha256"], len(items)) != (definition["panel"], definition["panel_sha256"], definition["items"])
            or (ran["name"], ran["lock_sha256"], {p["name"]: p["version"] for p in ran["packages"]}) != (pins["name"], pins["lock_sha256"], definition["harness"])
            or not lane._SHA256.fullmatch(identity["model"]["sha256"])):
        raise lane.HarnessError("not the requested reference panel")
    return dict(version=1, scope="pilot_only", state="complete", plan_sha256=lane._digest(definition), answered=len(items),
                mean_score=report["summary"]["scores"]["mrcr_score"]["mean"], cut_off=sum(item["hit_token_cap"] for item in items),
                regrade="harness_only", seconds_charged=math.ceil(math.fsum(compare._attempt_times(report))),
                context_tokens=identity["server"]["context_tokens"], reply_limit=identity["limits"]["output_tokens_per_item"],
                seed=identity["generation"]["seed"], model_sha256=identity["model"]["sha256"])


def bundle(args) -> Dict[str, Any]:
    if args.advance or args.setups or args.packet_a:
        raise lane.HarnessError("no admission")
    definition = plan(args.panel)
    return {"plan": definition, "result": result(args.output, definition) if args.output else None}
