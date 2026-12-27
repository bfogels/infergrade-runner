"""Synthetic inputs for the real native IFEval writer (_write_ifeval_capability_run_artifact).

No evaluator runs: strict/loose result files, cases, predictions and summary are synthetic and mutually
consistent, exactly the shape the writer validates before writing capability_run.json beside summary.json.
"""
import json
import os
from types import SimpleNamespace

from infergrade import capabilities as caps
from infergrade.capabilities import CAPABILITY_BENCHMARKS
from infergrade.selection_identity import SORTED_UTF8_NEWLINE_SHA256_V1, selection_digest

N = 25  # canary tier denominator


def write_bundle(root, passes=20, generation_failures=0, gate="passed", status="completed", directory="ifeval"):
    spec = CAPABILITY_BENCHMARKS["ifeval"]
    bench = os.path.join(root, "artifacts", "capability", directory)
    os.makedirs(bench)
    cases, predictions, strict, loose = [], [], [], []
    for i in range(N):
        prompt = "Synthetic prompt %d" % i
        ids = ["punctuation:no_comma"]
        cases.append({"case_id": "ifeval_%03d" % i, "prompt": prompt, "instruction_id_list": ids})
        ok = i < passes
        failed = i >= N - generation_failures
        response = "" if failed else "Synthetic response %d" % i
        predictions.append({"case_id": "ifeval_%03d" % i, "response": response,
                            "generation_status": "failed" if failed else "completed"})
        for rows in (strict, loose):
            rows.append({"prompt": prompt, "instruction_id_list": ids, "response": response,
                         "follow_instruction_list": [ok], "follow_all_instructions": ok})
    with open(os.path.join(bench, "benchmark_metadata.json"), "w") as handle:
        json.dump({"selection_sha256": selection_digest([c["case_id"] for c in cases], SORTED_UTF8_NEWLINE_SHA256_V1)}, handle)
    for name, rows in (("strict_results.jsonl", strict), ("loose_results.jsonl", loose)):
        with open(os.path.join(bench, name), "w") as handle:
            handle.write("".join(json.dumps(row) + "\n" for row in rows))
    summary = {"benchmark_id": "ifeval", "display_name": "IFEval", "status": status,
               "scoring_policy": "ifeval_native_packaged_v1",
               "primary_metric": {"name": "prompt_strict_accuracy",
                                  "value": None if status == "not_comparable" else round(passes / float(N), 6)},
               "metrics": {"prompt_strict_accuracy": round(passes / float(N), 6),
                           "prompt_strict_correct_count": passes, "total_count": N},
               "native_evaluator": {"protocol_id": "ifeval_native_packaged_v1"},
               "output_shape_gate": {"status": gate}}
    if generation_failures:
        summary["generation_failure_severity"] = "partial"
    with open(os.path.join(bench, "summary.json"), "w") as handle:
        json.dump(summary, handle)
    request = SimpleNamespace(tier="canary", model="synthetic/model", quant_artifact="synthetic.gguf",
                              quant_artifact_sha256="b" * 64, backend="llama_cpp", execution_mode="local_native",
                              generation_preset="default")
    caps._write_ifeval_capability_run_artifact(request, spec, bench, cases, predictions, summary)
    return bench
