"""Private, offline public benchmark plans. Planning never admits a job or produces evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import experimental_jobs as jobs, public_harness as lane

# The first reference cell. Only Runner supplies the sampling policy and artifact identity.
# Keep planned panels out of list_panels() until execution and regrade gates support them.
IFBENCH = lane.IFBENCH_PILOT
SPARK = "spark-x2.6-4b-q4"
MODEL_SHA = "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a"


def _full_panel(short: dict, raw: bytes, pin: dict) -> dict:
    """Preserve raw file order. The integrated subset also has an independent row digest."""
    if len(raw) != pin["size_bytes"] or hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise lane.HarnessError("the prepared dataset differs from its pin")
    try:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        keys = [row["key"] for row in rows]
        prompts = [row["prompt"] for row in rows]
        if (not all(isinstance(s, str) and s.strip() for s in keys + prompts)
                or not len(rows) == len(set(keys)) == len(set(prompts)) == short["dataset"]["rows"]):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise lane.HarnessError("incomplete or ambiguous IFBench file") from None
    lane.panel_rows(short, raw)
    digest = hashlib.sha256("".join(map(lane._canonical_row, rows)).encode()).hexdigest()
    panel = dict(short, panel_id=IFBENCH, item_ids=keys, rows_sha256=digest,
                 selection_rule="all rows in pinned file order")
    return panel


def _sources(panel_id: str) -> Tuple[dict, dict, dict]:
    """Check the same pins for a path-free preview and local materialization."""
    if panel_id != IFBENCH:
        raise lane.HarnessError("no offline plan for this panel")
    short = lane.load_panel("ifbench-30-v1")
    spec = lane.harness_pins(lane.load_pins(), "evalscope")
    pin = spec["scorers"]["ifbench"]["files"][short["dataset"]["file"]]
    if short["dataset"]["rows"] != 300 or pin["sha256"] != lane.IFBENCH_DATA_SHA:
        raise lane.HarnessError("IFBench plan requires the original 300-row dataset")
    return short, spec, pin


def materialize_panel(panel_id: str, cache: Path) -> Tuple[Path, dict, List[dict]]:
    """Return local harness home, resolved panel and native rows for staging or offline review."""
    short, spec, pin = _sources(panel_id)
    home = lane.harness_home(spec, cache)
    path = home / "scorers" / "ifbench" / short["dataset"]["file"]
    if not path.is_file():
        raise lane.HarnessError("no prepared IFBench dataset in this cache")
    panel = _full_panel(short, path.read_bytes(), pin)
    return home, panel, lane.read_rows(home, panel)


def _definition(panel_id: str) -> Dict[str, Any]:
    short, spec, _ = _sources(panel_id)
    scorer = spec["scorers"]["ifbench"]
    count, reply, context = short["dataset"]["rows"], 32768, 49152
    job = {"job_version": 1, "type": "public-benchmark", "setup": SPARK,
           "panel": panel_id, "protocol": "reference_v1",
           "limits": {"output_tokens_per_item": reply, "total_output_tokens": count * reply,
                      "wall_seconds": 14400, "request_timeout_seconds": 1200}}
    sampler = {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
               "source": "https://huggingface.co/XHToken/Spark-X2.6-4B/blob/"
                         "12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}
    sampling = {"sampler": sampler, "seed": 1}
    request = {**job, **sampling}
    return {"status": "plan_only", "job": job, "benchmark": "ifbench", "items": count,
            "harness": spec["name"], "harness_version": spec["packages"][0]["version"],
            "scorer_commit": scorer["commit"], "dataset_sha256": lane.IFBENCH_DATA_SHA, "model_sha256": MODEL_SHA,
            "context_tokens": context, "gpu_layers": 99, **sampling,
            "generation_config": lane.generation_config(request)}


def build_request(panel_id: str, setups: Path) -> Dict[str, Any]:
    """Resolve the local request from pins, never from a caller-supplied preview or job.

    The executable hash is the operator's declaration. Packet A provenance and an observed
    CUDA slot must be checked separately before this panel can be enabled.
    """
    definition = _definition(panel_id)
    try:
        request = jobs.build_request(definition["job"], jobs.load_setups(setups))
    except jobs.JobError as error:
        raise lane.HarnessError(str(error)) from None
    request = lane.validate_request(dict(request, seed=definition["seed"], sampler=definition["sampler"]))
    server, model = request["server"], request["model"]
    if (server["mode"] != "managed" or server["context_tokens"] != definition["context_tokens"]
            or server["gpu_layers"] != definition["gpu_layers"] or model["label"] != SPARK
            or model["sha256"] != MODEL_SHA or request.get("concurrency", 1) != 1
            or lane.generation_config(request) != definition["generation_config"]):
        raise lane.HarnessError("expected the pinned Spark Q4_K_M managed setup with 49152 context and 99 GPU layers")
    lane.check_files(request)
    return request


def plan(panel_id: str, *, setups: Optional[Path] = None, cache: Optional[Path] = None) -> Dict[str, Any]:
    """Return path-free requested settings. Optional local checks do not establish readiness."""
    result = _definition(panel_id)
    if setups is not None:
        build_request(panel_id, setups)
    result.update(setup_files_checked=setups is not None, dataset_checked=cache is not None)
    if cache is not None:
        _, panel, _ = materialize_panel(panel_id, cache)
        result["panel_sha256"] = lane._digest(panel)
    return result
