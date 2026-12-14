"""Synthetic inputs for the real quant-fidelity writer (capabilities.attach_quant_fidelity_capability_artifact).

No model, corpus or llama.cpp perplexity runs: a synthetic FidelityExecution is handed to the real writer,
which writes fidelity_raw.json, summary.json and capability_run.json under
<root>/artifacts/capability/perplexity_reference_v1/ exactly as a run does.
"""
import os

from infergrade import capabilities as caps
from infergrade.models import CapabilityExecution, FidelityExecution, RunRequest

CONTEXT = {"corpus_id": "synthetic-corpus", "corpus_revision": "synthetic-revision",
           "protocol_id": "synthetic-protocol", "protocol_parameters": {"max_tokens": 128}}


def fidelity(state, value=None, reasons=()):
    """``measured`` with a perplexity value, or skipped / not_yet_measured / not_comparable without one."""
    metrics = {"perplexity": dict(CONTEXT, value=value, stderr=0.1, corpus_token_count=128,
                                  corpus_byte_count=512, duration_seconds=1.0)} if value is not None else {}
    return FidelityExecution(state=state, reason_codes=list(reasons), metrics=metrics, context=dict(CONTEXT))


def write_bundle(root, run):
    request = RunRequest(model="synthetic/model", backend="llama.cpp", tier="canary", use_case="quant_fidelity",
                         output_dir=root, benchmark_check_ids=["perplexity_reference_v1"], simulate=False,
                         quant_artifact="synthetic.gguf", quant_artifact_sha256="c" * 64)
    execution = CapabilityExecution(use_case="quant_fidelity", suite_id=None, suite_ids=[], benchmark_tier="canary",
                                    benchmark_group_ids=[], benchmark_check_ids=[], components=[], score=None,
                                    score_method=None, component_scores={}, confidence=None, status="completed")
    path = caps.attach_quant_fidelity_capability_artifact(request, execution, run, root, {}, {}, {}, "synthetic-backend")
    return os.path.dirname(path)
