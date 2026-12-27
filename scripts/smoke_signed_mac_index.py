"""Run with the signed app's Python, outside the checkout in a disposable home.

Use each locked harness's own mock provider. No inference, benchmark datasets
or scores. A signed interpreter can reject wheels even when preparation passes.
"""

import json
from pathlib import Path
import subprocess
import sys


def inspect_reply():
    from inspect_ai import Task, eval
    from inspect_ai.dataset import Sample
    from inspect_ai.log import read_eval_log
    from inspect_ai.model import ModelOutput, ModelUsage, get_model

    task = Task(dataset=[Sample(input="Synthetic installation check", id="fixture")], name="synthetic")
    reply = ModelOutput.from_content(model="mockllm", content="fixture reply")
    # Supplying mock usage avoids a tokenizer download.
    reply.usage = ModelUsage(input_tokens=4, output_tokens=2, total_tokens=6)
    model = get_model("mockllm/model", custom_outputs=[reply])
    result, = eval(task, model=model, log_dir="logs", display="none")
    if result.status != "success":
        raise RuntimeError(result.error)
    path, = Path("logs").glob("*.eval")
    sample, = read_eval_log(str(path)).samples
    if sample.output.completion != "fixture reply":
        raise RuntimeError("Inspect did not save the fixture reply")


def evalscope_reply():
    from evalscope.run import run_task

    fixture = Path.cwd() / "synthetic.jsonl"
    fixture.write_text(json.dumps(dict(question="Synthetic installation check", A="alpha", B="beta", answer="A")) + "\n")
    run_task(dict(model="mockllm/model", eval_type="mock_llm", dataset_hub="local",
                  datasets=["general_mcq"], dataset_args={"general_mcq": {"dataset_id": str(fixture)}},
                  eval_batch_size=1, work_dir=str(Path.cwd() / "logs"), no_timestamp=True, limit=1))
    path, = Path("logs/predictions").rglob("*.jsonl")
    record, = path.read_text().splitlines()
    if json.loads(record)["model_output"]["choices"][0]["message"]["content"] != "Default output from mockllm/model":
        raise RuntimeError("EvalScope did not save the fixture reply")


def smoke():
    resources = Path(sys.executable).resolve().parents[2]
    sys.path.insert(0, str(resources / "runner-core/src"))
    from infergrade import public_harness

    cache = Path.cwd() / "harness"
    cache.mkdir(mode=0o700)
    for name in ("inspect", "evalscope"):
        home = public_harness.prepare(cache, name=name, benchmarks=())
        slot = (home / "venv").resolve(strict=True)
        again = public_harness.prepare(cache, name=name, benchmarks=())
        if (again / "venv").resolve(strict=True) != slot:
            raise RuntimeError(f"{name} did not reuse its installed tools")
        work = Path.cwd() / name
        work.mkdir()
        subprocess.run([str(slot / "bin/python"), "-I", "-B", str(Path(__file__).resolve()), name],
                       cwd=work, check=True, timeout=180)
        print(f"{name}: one synthetic answer saved and re-read", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        smoke()
    else:
        private = Path(sys.prefix).resolve().parent / "python-runtime"
        if private.is_symlink() or Path(sys.base_prefix).resolve() != private:
            raise RuntimeError("The smoke test did not use a private copy of the bundled Python")
        {"inspect": inspect_reply, "evalscope": evalscope_reply}[sys.argv[1]]()
