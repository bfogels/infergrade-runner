"""Private, offline public benchmark plans. Planning never admits a job or produces evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from . import experimental_jobs as jobs, public_harness as lane

# The first reference cell. Only Runner supplies the sampling policy and artifact identity.
# Keep planned panels out of list_panels() until execution and regrade gates support them.
IFBENCH = "ifbench-all-pilot-v1"
SPARK = "spark-x2.6-4b-q4"
MODEL_SHA = "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a"
DATA_SHA = "a2bf7b8e7ed11d39c65b4ec781da8b99663ed0121f97033d70fcecb61f8a9d85"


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
    lane.panel_rows(panel, raw)
    return panel


def plan(panel_id: str, *, setups: Optional[Path] = None, cache: Optional[Path] = None) -> Dict[str, Any]:
    """Return path-free requested settings. Optional local checks do not establish readiness."""
    if panel_id != IFBENCH:
        raise lane.HarnessError("no offline plan for this panel")
    short = lane.load_panel("ifbench-30-v1")
    pins = lane.load_pins()
    spec = lane.harness_pins(pins, "evalscope")
    scorer = spec["scorers"]["ifbench"]
    data = short["dataset"]
    pin = scorer["files"][data["file"]]
    count, reply, context = data["rows"], 32768, 49152
    if count != 300 or pin["sha256"] != DATA_SHA:
        raise lane.HarnessError("IFBench plan requires the original 300-row dataset")
    job = {"job_version": 1, "type": "public-benchmark", "setup": SPARK,
           "panel": panel_id, "protocol": "reference_v1",
           "limits": {"output_tokens_per_item": reply, "total_output_tokens": count * reply,
                      "wall_seconds": 14400, "request_timeout_seconds": 1200}}
    sampler = {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
               "source": "https://huggingface.co/XHToken/Spark-X2.6-4B/blob/"
                         "12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}
    sampling = {"sampler": sampler, "seed": 1}
    request = {**job, **sampling}
    if setups is not None:
        try:
            request = lane.validate_request({**jobs.build_request(job, jobs.load_setups(setups)), **sampling})
        except jobs.JobError as error:
            raise lane.HarnessError(str(error)) from None
        server, model = request["server"], request["model"]
        if (server["mode"] != "managed" or server["context_tokens"] != context or server["gpu_layers"] != 99
                or model["label"] != SPARK or model["sha256"] != MODEL_SHA):
            raise lane.HarnessError("expected the pinned Spark Q4_K_M managed setup with 49152 context and 99 GPU layers")
        lane.check_files(request)
    result = {"status": "plan_only", "job": job, "benchmark": "ifbench", "items": count,
              "harness": spec["name"], "harness_version": spec["packages"][0]["version"],
              "scorer_commit": scorer["commit"], "dataset_sha256": DATA_SHA, "model_sha256": MODEL_SHA,
              "context_tokens": context, "gpu_layers": 99, **sampling,
              "generation_config": lane.generation_config(request),
              "setup_files_checked": setups is not None, "dataset_checked": cache is not None}
    if cache is not None:
        path = lane.harness_home(spec, cache) / "scorers" / "ifbench" / data["file"]
        if not path.is_file():
            raise lane.HarnessError("no prepared IFBench dataset in this cache")
        panel = _full_panel(short, path.read_bytes(), pin)
        result["panel_sha256"] = lane._digest(panel)
    return result
