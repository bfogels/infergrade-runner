"""Offline custody of the official IFBench and IFStruct scorers.

The bundle is data plus pure Python: no interpreter and no compiled code. It
runs under the native IFEval bundle's interpreter and dependencies, so both are
verified before each use. Because its contents are the same on every platform,
the receipt is pinned here rather than generated while packaging.
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from infergrade import native_ifeval
from infergrade.model_chat_template import MODEL_CHAT_TEMPLATE_PRESET

RECEIPT_NAME = "infergrade-public-evaluators-receipt.json"
# Update both together, from scripts/prepare_public_evaluators.py, when a pinned scorer changes.
RECEIPT_SHA256 = "c89603395bd86808a8603f825ec9e559f6878a8c38384649e1daac9ba408fbad"
MANIFEST_SHA256 = "9211fceb103a73bcfaecddb3c7a37eeaab181654c1dfe17aec37e0f25caa2636"

IFBENCH, IFSTRUCT = "ifbench_v1", "ifstruct_v1"
PROTOCOL_IDS = {
    IFBENCH: "ifbench_official_scorer_native_v1",
    IFSTRUCT: "ifstruct_official_validator_native_v1",
}
LABELS = {IFBENCH: "packaged IFBench scorer", IFSTRUCT: "packaged IFStruct validator"}
# What is done to a reply before the official code sees it; part of protocol identity. IFBench's README says
# to score "the answer without the reasoning chains". IFStruct's own validator already removes them.
REPLY_PREPARATION = {IFBENCH: "remove_tagged_reasoning_v1", IFSTRUCT: "none"}
# Scoring one reply takes milliseconds. These only stop a reply built to hang the scorer.
STARTUP_SECONDS, REPLY_SECONDS, TOTAL_SECONDS = 120.0, 30.0, 900.0
PROGRESS_NAME = "item_progress.jsonl"
SOURCE_CASE_COUNTS = {IFBENCH: 300, IFSTRUCT: 2000}
# Digest of the sorted case ids for every reviewed sample size.
SELECTIONS = {
    IFBENCH: {
        25: "ce727a12f9d93e588e4254f565e1a86e2449cd480e4ce4799238dacb28910c08",
        300: "25ed22988cb9684a8de9fc74c603e79ef44792f0e3bfd4c3b9e74c2e2a301c87",
    },
    IFSTRUCT: {
        20: "c9b19c842fcdf414f68a3e609709200026bff7bed22ddf56bed59201987f886a",
        200: "c3c0646997a6af39d2b0321a255e91ce5352519373059ea4b5ce94fc1465e2be",
    },
}


def bundle_root() -> Path:
    explicit = os.environ.get("INFERGRADE_PUBLIC_EVALUATORS_BUNDLE")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return native_ifeval.bundle_root().parent / "public-evaluators"


def verify_bundle(root=None) -> Path:
    """Check every packaged file against the receipt pinned in Runner."""
    root = Path(root or bundle_root()).resolve()
    path = root / RECEIPT_NAME
    if not path.is_file() or path.stat().st_size > 1024 * 1024:
        raise ValueError("packaged public benchmark scorers are missing")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECEIPT_SHA256:
        raise ValueError("packaged public benchmark scorers differ from the reviewed release")
    receipt = json.loads(raw)
    files = receipt["files"]
    if receipt["manifest_sha256"] != MANIFEST_SHA256 or files.get("manifest.json") != MANIFEST_SHA256:
        raise ValueError("public benchmark scorer manifest differs from the reviewed pin")
    found, folders = set(), set()
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise ValueError("packaged public benchmark scorers contain a link")
        if candidate.is_file():
            found.add(candidate.relative_to(root).as_posix())
        elif candidate.is_dir():
            folders.add(candidate.relative_to(root).as_posix())
    expected_folders = {parent.as_posix() for name in files for parent in Path(name).parents} - {"."}
    if found != set(files) | {RECEIPT_NAME} or folders != expected_folders:
        raise ValueError("packaged public benchmark scorers have added or missing files")
    for name, expected in files.items():
        if native_ifeval._digest(root.joinpath(*native_ifeval._relative(name).parts)) != expected:
            raise ValueError("a packaged public benchmark scorer file failed verification")
    return root


def _verified(benchmark_id):
    try:
        base, base_receipt, base_identity = native_ifeval.verify_bundle()
    except ValueError as exc:
        raise ValueError("the %s runs on the Python packaged for IFEval, which failed its check: %s"
                         % (LABELS[benchmark_id], exc)) from exc
    root = verify_bundle()
    identity = {
        "protocol_id": PROTOCOL_IDS[benchmark_id],
        "reply_preparation": REPLY_PREPARATION[benchmark_id],
        "manifest_sha256": MANIFEST_SHA256,
        "bundle_receipt_sha256": RECEIPT_SHA256,
        "python_version": base_identity["python_version"],
        "target": base_identity["target"],
        "interpreter_sha256": base_identity["interpreter_sha256"],
        "base_bundle_receipt_sha256": base_identity["bundle_receipt_sha256"],
    }
    return base, base_receipt, root, identity


def _execute(base, base_receipt, root, command, benchmark_id, extra=(), timeout=300):
    args = [command, "--benchmark", benchmark_id, "--base", str(base), *extra]
    return native_ifeval._execute(base, base_receipt, args, timeout=timeout, bootstrap=root / "bootstrap.py",
                                  label=LABELS[benchmark_id])


def _evaluate(base, base_receipt, root, benchmark_id, output):
    """Score every reply, restarting past any single reply that stalls the official code.

    The scorer writes one progress line per reply. Time is kept here, not in the scorer, because a hung
    regular expression would also stop a timer running inside it.
    """
    progress = output / PROGRESS_NAME
    progress.write_text("", encoding="utf-8")
    case_ids = [json.loads(line)["case_id"] for line in (output / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    command = native_ifeval._command(base, base_receipt, [
        "evaluate", "--benchmark", benchmark_id, "--base", str(base), "--output-dir", str(output),
        "--parent-seconds", str(TOTAL_SECONDS)], root / "bootstrap.py")
    deadline = time.monotonic() + TOTAL_SECONDS
    while True:
        seen = progress.stat().st_size
        changed, ready = time.monotonic(), False
        # The scorer exits when this pipe closes, so it cannot outlive a Runner that was stopped.
        child = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.PIPE, env=native_ifeval._environment())
        try:
            while child.poll() is None:
                time.sleep(0.05)
                now, size = time.monotonic(), progress.stat().st_size
                if size != seen:
                    seen, changed, ready = size, now, True
                if now > deadline or now - changed > (REPLY_SECONDS if ready else STARTUP_SECONDS):
                    break
        finally:
            stalled = child.poll() is None
            if stalled:
                child.kill()
            child.wait(timeout=10)
            child.stdin.close()
        if not stalled:
            if child.returncode != 0:
                # Never quote the scorer's own message: it can contain evaluated text.
                raise RuntimeError("%s failed; no score was accepted" % LABELS[benchmark_id])
            return
        if time.monotonic() > deadline or not ready:
            raise RuntimeError("%s did not finish in time; no score was accepted" % LABELS[benchmark_id])
        # Drop a half-written last line, then record the stalled reply as a scorer error and go on.
        lines = [line for line in progress.read_text(encoding="utf-8").split("\n")[:-1] if line]
        done = {json.loads(line).get("case_id") for line in lines}
        stuck = next((item for item in case_ids if item not in done), None)
        if stuck is not None:
            lines.append(json.dumps({"case_id": stuck, "timed_out": True}))
        progress.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def preflight(benchmark_id):
    base, base_receipt, root, identity = _verified(benchmark_id)
    probe = json.loads(_execute(base, base_receipt, root, "probe", benchmark_id, timeout=STARTUP_SECONDS))
    if (probe.get("python_version") != identity["python_version"]
            or probe.get("case_count") != SOURCE_CASE_COUNTS[benchmark_id]
            or probe.get("manifest_sha256") != MANIFEST_SHA256):
        raise ValueError("public benchmark scorer probe failed")
    return identity


def run_evaluator(benchmark_id, command, output_dir, limit=None, expected_identity=None):
    if command not in ("prepare", "evaluate"):
        raise ValueError("unsupported native evaluator command")
    base, base_receipt, root, identity = _verified(benchmark_id)
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("public benchmark scorer changed after case preparation")
    output = Path(output_dir).resolve()
    if command == "evaluate":
        _evaluate(base, base_receipt, root, benchmark_id, output)
        return identity
    if limit not in SELECTIONS[benchmark_id]:
        raise ValueError("unreviewed sample size for %s" % benchmark_id)
    _execute(base, base_receipt, root, command, benchmark_id, ["--output-dir", str(output), "--limit", str(limit)])
    return identity


def prepared_input_receipt(benchmark_id, output_dir, expected_count):
    """Seal exact scorer inputs before generation and verify them before scoring."""
    expected = SELECTIONS[benchmark_id].get(expected_count)
    if expected is None:
        raise ValueError("unreviewed sample size for %s" % benchmark_id)
    output = Path(output_dir)
    key = "key" if benchmark_id == IFBENCH else "seed"
    metadata = json.loads((output / "benchmark_metadata.json").read_bytes())
    inputs = [json.loads(line) for line in (output / "input_data.jsonl").read_text(encoding="utf-8").splitlines()]
    cases = [json.loads(line) for line in (output / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    ids = [str(row[key]) for row in inputs]
    selected = hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()
    if (len(set(ids)) != expected_count or len(ids) != expected_count or selected != expected
            or metadata.get("case_count") != expected_count or metadata.get("selection_sha256") != expected):
        raise ValueError("prepared %s cases differ from the reviewed sample" % benchmark_id)
    bound = [{"case_id": str(row[key]), "prompt": row["prompt"], "scorer_input_sha256": hashlib.sha256(json.dumps(
        row, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()} for row in inputs]
    if cases != bound:
        raise ValueError("prepared %s cases are not bound to their scorer inputs" % benchmark_id)
    return {
        "input_files_sha256": {name: native_ifeval._digest(output / name)
                               for name in ("cases.jsonl", "input_data.jsonl", "benchmark_metadata.json")},
        "case_count": expected_count, "selection_sha256": selected}


def unsupported_reason(request, benchmark_ids):
    """Why these checks cannot run as requested, or None. They are scored only on chat-format replies."""
    selected = [item for item in benchmark_ids if item in PROTOCOL_IDS]
    if not selected or request.simulate:
        return None
    names, needs = " and ".join(selected), "needs" if len(selected) == 1 else "need"
    if request.execution_mode != "local_native" or request.backend != "llama.cpp":
        return ("%s %s the llama.cpp backend in execution mode local_native, because other modes send the model "
                "raw text. Change the execution mode or remove the check." % (names, needs))
    if request.generation_preset != MODEL_CHAT_TEMPLATE_PRESET:
        return ("%s %s generation preset %s, so the model is asked in its own chat format. The requested preset is "
                "%s." % (names, needs, MODEL_CHAT_TEMPLATE_PRESET, request.generation_preset or "the default"))
    return None
