#!/usr/bin/env python3
"""Run the capability index for one model file on this machine (experimental candidate).

  python3 scripts/capability_index.py plan   --model spark-x2.6-4b --tier standard
  python3 scripts/capability_index.py run    --model spark-x2.6-4b --tier standard
  python3 scripts/capability_index.py report --output index-runs/spark-x2.6-4b-q4_k_m-standard
  python3 scripts/capability_index.py compare index-runs/model-a-standard index-runs/model-b-standard

One command asks one model the index's components and writes `index-report.txt`. Questions, prompts,
answer reading and grading are the pinned public harnesses' own (EvalScope and Inspect). This command
only starts the pinned llama-server, hands each panel to the public benchmark lane and adds up what the
lane reports. The same command again continues a stopped run. Nothing is uploaded.
See docs/capability_index_run.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import server_packet_a as packet  # noqa: E402 - the helpers that already ran on the two-GPU server
from infergrade import public_harness as lane  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402

VERSION = "infergrade.capability_index_run.candidate_1"
INDEX = "capability-index-v1.0-candidate.1"
HF = "https://huggingface.co/"

# What is asked ---------------------------------------------------------------------------------------
# The draft index (runtime/index_components/capability-index-v1.json) has four categories of equal weight, with
# benchmarks of equal weight inside each. Only components that run here are listed. The index number is the
# mean of the categories that were measured, and the report names what is missing.
# `floor` is what guessing scores: for MMLU-Pro the mean of one over the number of choices on the pinned panel, for BBEH
# mini the random baseline on its authors' leaderboard. A score at the floor says nothing about the model.
COMPONENTS: Dict[str, Dict[str, Any]] = {
    "ifbench": {"name": "IFBench", "category": "context_and_instructions", "metric": "prompt_level_loose",
                "harness": "evalscope", "reply": 16384, "tokens_guess": 8000, "floor": 0.0},
    "mmlu_pro": {"name": "MMLU-Pro", "category": "reasoning_and_knowledge", "metric": "correct",
                 "harness": "inspect", "reply": 8192, "tokens_guess": 3000, "floor": 0.1125},
    "bbeh_mini": {"name": "BBEH mini", "category": "reasoning_and_knowledge", "metric": "correct",
                  "harness": "inspect", "reply": 16384, "tokens_guess": 8000, "floor": 0.084},
    # OpenAI's MRCR with 8 needles, conversations of 16K to 32K tokens. The score is a similarity from 0 to 1, and a model
    # that repeats a wrong one of the eight answers still scores about 0.19 (docs/mrcr.md). Long conversations are asked
    # one at a time: reading them is most of the work, and several at once would need several times the memory.
    "mrcr": {"name": "MRCR", "category": "context_and_instructions", "metric": "mrcr_score", "continuous": True, "one_at_a_time": True,
             "harness": "evalscope", "reply": 8192, "tokens_guess": 2500, "floor": 0.19},
}
# The draft's four categories weigh the same, and so do the benchmarks within one.
CATEGORIES = {"reasoning_and_knowledge": "Reasoning and knowledge", "context_and_instructions": "Context and instructions",
              "coding": "Coding", "tool_use": "Tool use"}
NOT_IN_THIS_RUN = {"coding": ["Terminal-Bench", "SciCode"], "tool_use": ["no component yet"]}
THINKING_LEFT = 0.01  # above this share of replies with thinking text inside the answer, a score is not counted
CUT_OFF_MUCH = 0.10  # above this share of cut-off replies, the reply limit may decide the score
# A tier is a time budget. Each panel is fixed, and the smaller ones are parts of the complete ones.
TIERS: Dict[str, Dict[str, str]] = {
    "quick": {"ifbench": "ifbench-30-v1", "mmlu_pro": "mmlu-pro-28-v1", "bbeh_mini": "bbeh-mini-46-v1", "mrcr": "mrcr-8needle-32k-24-v1"},
    "standard": {"ifbench": "ifbench-100-v1", "mmlu_pro": "mmlu-pro-compare-200-v1", "bbeh_mini": "bbeh-mini-115-v1", "mrcr": "mrcr-8needle-32k-48-v1"},
    "full": {"ifbench": "ifbench-300-v1", "mmlu_pro": "mmlu-pro-compare-1000-v1", "bbeh_mini": "bbeh-mini-460-v1", "mrcr": "mrcr-8needle-32k-v1"},
}
PROTOCOL = "reference_v1"  # thinking on, the sampler from the model's card
PROMPT_ROOM = 8192  # context beside the reply, for the question and the chat template
LONG_PROMPT_MARGIN = 1.2  # a panel that records its lengths counts them with o200k_base; a model's own tokenizer may need more
REQUEST_SECONDS = 3600  # the longest silence of one request
LIMIT_STEPS = (1024, 2048, 4096, 8192, 16384, 32768)
BREAKDOWNS = {"server_exited", "harness_failed", "interrupted", "killed", "failed"}  # continue from the saved replies
MOST_BREAKDOWNS = 3
BUSY_MINUTES, BUSY_POLL = 30, 15  # how long to wait for another benchmark or model server to end, and how often to look

# Models with a pinned file and the sampler their card names. Any other model comes as a JSON file, see the guide.
MODELS: Dict[str, Dict[str, Any]] = {
    "lfm3-1.7b": {
        "label": "lfm3-1.7b-q4_k_m", "file": packet.MODEL["file"], "bytes": packet.MODEL["size_bytes"], "sha256": packet.MODEL["sha256"],
        "url": packet.MODEL["url"], "cards": "0",
        "sampler": {"settings": {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
                    "source": HF + "LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/README.md"}},
    "spark-x2.6-4b": {
        "label": "spark-x2.6-4b-q4_k_m", "file": "Spark-X2.6-4B-Q4_K_M.gguf", "bytes": 2600225280,
        "sha256": "4a4bc916769115e091a3c3703b61d68be382845284a5d316657c2b9e9ca32c6a", "cards": "0",
        "url": HF + "Xylolabs/Spark-X2.6-4B-GGUF/resolve/51c4cb98f8a6177c32de8b520625a9e566fa5cdd/Spark-X2.6-4B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
                    "source": HF + "XHToken/Spark-X2.6-4B/blob/12ccdad6047e5a42fc84915b73ec854b50b6cba5/README.md"}},
    "minicpm5-15b-a2.5b": {
        "label": "minicpm5-15b-a2.5b-q4_k_m", "file": "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "bytes": 9115883936,
        "sha256": "658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523", "cards": "0",
        "url": HF + "openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 1.0, "top_p": 0.95, "min_p": 0.0},
                    "source": HF + "openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/README.md"}},
    "ornith-1.5-35b-a3b": {
        "label": "ornith-1.5-35b-a3b-q4_k_m", "file": "Ornith-1.5-35B-Q4_K_M.gguf", "bytes": 21713463040,
        "sha256": "42739874cc2ccfdb8523b23fbe52e29b2a7555c8176737ca9ca0b5d59859d41f", "cards": "0,1",
        "url": HF + "ornith-ai/Ornith-1.5-35B-A3B-GGUF/resolve/12393612fd4f730ff5aadc23e9b8f9648aa49ceb/Ornith-1.5-35B-Q4_K_M.gguf",
        "sampler": {"settings": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                    "source": HF + "ornith-ai/Ornith-1.5-35B-A3B/blob/10fbf86fed7ecee4a061f8b499a618f46001cac1/README.md"}},
}


class IndexError_(RuntimeError):
    """The message is for the person at the terminal."""


# Machine and files -------------------------------------------------------------------------------------

def accelerator() -> str:
    system, machine = platform.system(), platform.machine()
    if system == "Darwin" and machine == "arm64":
        return "metal"
    if system == "Linux" and machine == "x86_64":
        return "cuda" if packet.command_output("nvidia-smi", "--query-gpu=index", "--format=csv,noheader").strip() else "cpu"
    raise IndexError_("this command runs on Linux x86_64 and on Apple Silicon Macs")


RUNTIMES = {**packet.RUNTIMES, "metal": "llama-cpp-b13368-macos-aarch64-metal"}


def runtime_pin(kind: str) -> Dict[str, Any]:
    releases = json.loads((ROOT / "runtime/llama_cpp_native_releases.json").read_text())["runtimes"]
    return dict(next(entry["archive"] for entry in releases if entry["runtime_id"] == RUNTIMES[kind]))


def sha256_of(path: Path) -> str:
    return lane._sha256_file(path)


def fetch(url: str, target: Path, sha256: str, size: int, say: Callable[[str], None]) -> None:
    """Get one pinned file. A broken connection continues where it stopped. The digest decides."""
    if target.is_file() and target.stat().st_size == size and sha256_of(target) == sha256:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial, tries = target.with_name(target.name + ".partial"), 0
    say("fetching %s, %.1f GB" % (target.name, size / 1e9))
    while True:
        have = partial.stat().st_size if partial.is_file() else 0
        if have >= size:
            break
        try:
            request = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("ab" if have and response.status == 206 else "wb") as handle:
                shown = time.monotonic()
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    handle.write(block)
                    if time.monotonic() - shown > 30:
                        shown = time.monotonic()
                        say("  %s: %.1f of %.1f GB" % (target.name, handle.tell() / 1e9, size / 1e9))
            tries = 0
        except (OSError, urllib.error.URLError) as error:
            tries += 1
            if tries > 8:
                raise IndexError_("could not fetch %s: %s" % (target.name, error)) from error
            time.sleep(min(60, 5 * tries))
    if partial.stat().st_size != size or sha256_of(partial) != sha256:
        partial.unlink()
        raise IndexError_("%s is not the pinned file; it was removed, run the command again" % target.name)
    partial.replace(target)


def server_files(files: Path, kind: str, binary: Optional[str], say: Callable[[str], None]) -> Dict[str, str]:
    if binary:
        path = Path(binary).expanduser().resolve()
        if not path.is_file():
            raise IndexError_("there is no server binary at %s" % path)
        return {"server": str(path), "server_sha256": sha256_of(path), "runtime": "given by --server-binary"}
    pin = runtime_pin(kind)
    archive = files / (RUNTIMES[kind] + ".tar.gz")
    fetch(pin["url"], archive, pin["sha256"], pin["size_bytes"], say)
    server = packet.unpack_server(archive, files / RUNTIMES[kind])
    return {"server": str(server), "server_sha256": sha256_of(server), "runtime": RUNTIMES[kind]}


def load_model(name: str) -> Dict[str, Any]:
    """A listed model, or a JSON file: label, sampler {settings, source}, and either url + sha256 + bytes or path."""
    if name in MODELS:
        return dict(MODELS[name])
    path = Path(name).expanduser()
    if not path.is_file():
        raise IndexError_("%s is neither a listed model (%s) nor a model JSON file" % (name, ", ".join(sorted(MODELS))))
    model = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("label", "sampler") if key not in model]
    if missing or not ("path" in model or all(key in model for key in ("url", "sha256", "bytes"))):
        raise IndexError_("the model file needs label, sampler, and either path or url with sha256 and bytes")
    model.setdefault("cards", "0")
    model.setdefault("file", Path(model.get("path") or model["url"]).name)
    return model


def model_file(model: Dict[str, Any], files: Path, say: Callable[[str], None]) -> Tuple[str, str]:
    if model.get("path"):
        path = Path(model["path"]).expanduser().resolve()
        if not path.is_file():
            raise IndexError_("there is no model file at %s" % path)
        digest = sha256_of(path)
        if model.get("sha256") not in (None, digest):
            raise IndexError_("the model file is not the one its sha256 names")
        return str(path), digest
    target = files / model["file"]
    fetch(model["url"], target, model["sha256"], model["bytes"], say)
    return str(target), model["sha256"]


def machine(kind: str) -> Dict[str, Any]:
    seen = packet.inventory(kind)
    chip = packet.command_output("sysctl", "-n", "machdep.cpu.brand_string").strip() if seen["system"] == "Darwin" else None
    return {"accelerator": kind, "system": seen["system"], "machine": seen["machine"], "os": seen["os"], "chip": chip,
            "gpus": [{key: gpu.get(key) for key in ("index", "name", "memory.total", "driver_version")} for gpu in seen["gpus"]],
            "cpu_count": seen["cpu_count"], "python": seen["python"]}


def commit() -> Optional[str]:
    done = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60)
    head = done.stdout.strip() if done.returncode == 0 else None
    if head and subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=60).stdout.strip():
        head += "+changes"
    return head


# One component ----------------------------------------------------------------------------------------

def context_for(reply: int, panel: Optional[Mapping[str, Any]] = None) -> int:
    """Context for one question in progress: the reply and room for the question. llama-server rounds each slot's
    context up to a multiple of 256 and the lane wants the exact figure confirmed, so this is a multiple of 1,024."""
    room = int(LONG_PROMPT_MARGIN * max(panel["prompt_tokens"])) if panel and "prompt_tokens" in panel else PROMPT_ROOM
    return -(-(reply + room) // 1024) * 1024


def request_for(component: str, panel: str, model: Mapping[str, Any], found: Mapping[str, str], kind: str,
                slots: int, seed: int, reply: int, hours: float) -> Dict[str, Any]:
    pinned = lane.load_panel(panel)
    count = len(pinned["item_ids"])
    request: Dict[str, Any] = {
        "request_version": lane.REQUEST_VERSION, "panel": panel, "protocol": PROTOCOL,
        "model": {"label": model["label"], "path": found["model"], "sha256": found["model_sha256"]},
        "server": {"mode": "managed", "binary": found["server"], "binary_sha256": found["server_sha256"],
                   "context_tokens": context_for(reply, pinned), "gpu_layers": 0 if kind == "cpu" else 99},
        "limits": {"output_tokens_per_item": reply, "total_output_tokens": min(50_000_000, (count + 8) * reply),
                   "wall_seconds": int(hours * 3600), "request_timeout_seconds": REQUEST_SECONDS},
        "sampler": model["sampler"]}
    if model["sampler"]["settings"]["temperature"] > 0:
        request["seed"] = seed
    if slots > 1 and not COMPONENTS[component].get("one_at_a_time"):
        request["concurrency"] = slots
    return request


def wait_until_free(say: Callable[[str], None]) -> None:
    """The lane refuses to start beside another model server or benchmark, or under memory pressure. Wait for it instead of failing."""
    waited, told = 0.0, False
    while waited < BUSY_MINUTES * 60:
        problem = lane.readiness_problem(lane.machine_sample(), lane.competing_benchmark())
        if not problem:
            return
        if not told:
            told = True
            say("   waiting, at most %d minutes: %s" % (BUSY_MINUTES, problem))
        time.sleep(BUSY_POLL)
        waited += BUSY_POLL


def run_component(folder: Path, request: Dict[str, Any], cards: Optional[str], say: Callable[[str], None]) -> Dict[str, Any]:
    """Run or continue one panel, then grade its saved replies again offline. Returns what the report needs."""
    cache, record_path, note = lane.default_cache(), folder / "run.json", {"outcome": None, "regrade": None, "problem": None}
    for _ in range(MOST_BREAKDOWNS):
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else None
        if record and record.get("state") == "complete" and (folder / "report.json").is_file():
            break
        wait_until_free(say)
        try:
            report = packet.on_gpus(cards, lambda: lane.run(request, folder, cache, resume=record is not None, say=lambda line: say("   " + line)))
        except lane.HarnessError as error:
            if str(error).startswith("interrupted"):  # stopped while the model was loading
                note["outcome"] = "interrupted"
                return note
            note["problem"] = str(error)
            if "not started:" in str(error):  # something else began in the moment between the two looks
                say("   %s; trying again" % error)
                time.sleep(BUSY_POLL)
                continue
            return note
        note["problem"], note["outcome"] = None, report["attempts"][-1]["outcome"]
        if report["state"] == "complete" or note["outcome"] not in BREAKDOWNS or note["outcome"] in ("interrupted", "killed"):
            break
        say("   %s; continuing from the saved replies" % note["outcome"])
    if not (folder / "report.json").is_file():
        return note
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    note["outcome"] = report["attempts"][-1]["outcome"]
    if report["state"] == "complete":
        try:
            regrade = lane.rescore(folder, cache)
            note["regrade"] = "matches" if regrade["harness_regrade_identical"] and regrade.get("authors_scorer_identical") is not False else "differs"
        except lane.HarnessError as error:
            note["regrade"] = "failed: %s" % error
    return note


# Adding up ---------------------------------------------------------------------------------------------

def wilson(passed: float, total: int, z: float = 1.959964) -> List[float]:
    if not total:
        return [0.0, 1.0]
    rate, spread = passed / total, z * z / total
    middle, half = (rate + spread / 2) / (1 + spread), z * math.sqrt(rate * (1 - rate) / total + spread / (4 * total)) / (1 + spread)
    return [max(0.0, middle - half), min(1.0, middle + half)]


def component_result(component: str, panel: str, folder: Path, note: Mapping[str, Any]) -> Dict[str, Any]:
    spec = COMPONENTS[component]
    result: Dict[str, Any] = {"component": component, "name": spec["name"], "panel": panel, "category": spec["category"], "floor": spec["floor"],
                              "questions": len(lane.load_panel(panel)["item_ids"]), "state": "not_run", "score": None, "counted": False,
                              "remarks": [], **note}
    path = folder / "report.json"
    if not path.is_file():
        return result
    report = json.loads(path.read_text(encoding="utf-8"))
    regraded = folder / "rescore.json"
    if regraded.is_file() and not str(result.get("regrade") or "").startswith("failed"):  # what the lane left in the folder decides
        second = json.loads(regraded.read_text(encoding="utf-8"))
        result["regrade"] = "matches" if second.get("harness_regrade_identical") and second.get("authors_scorer_identical") is not False else "differs"
        result["regraded_by"] = "the harness and the authors' scorer" if second.get("authors_scorer_identical") is not None else "the harness"
    summary, items = report["summary"], [item for item in report["items"] if "output_tokens" in item]
    limit = report["identity"]["limits"]["output_tokens_per_item"]
    def earned(item: Mapping[str, Any]) -> float:
        value = float((item.get("scores") or {}).get(spec["metric"], 0.0))
        return value if spec.get("continuous") else float(value >= 1.0)

    passed = [item for item in items if earned(item) > 0]
    tokens = sorted(item["output_tokens"] for item in items)
    wall = sum(attempt.get("wall_seconds") or 0 for attempt in report["attempts"])
    result.update(
        state=report["state"], answered=len(items), reply_limit=limit, thinking=(report.get("thinking") or {}).get("verdict"),
        cut_off=summary.get("hit_token_cap"), cut_off_and_passed=round(sum(earned(item) for item in passed if item.get("hit_token_cap")), 1),
        output_tokens=summary.get("output_tokens"), median_tokens=tokens[len(tokens) // 2] if tokens else None,
        generation_seconds=summary.get("generation_seconds"), wall_seconds=round(wall, 1),
        slots=report["identity"].get("concurrency", 1),
        tokens_per_second=round(summary["output_tokens"] / wall, 1) if wall and summary.get("output_tokens") else None,
        # What the score would have been under a smaller reply limit: a reply counts only if it passed and ended within the limit.
        passed_within={str(step): round(sum(earned(item) for item in passed if item["output_tokens"] <= step and not item.get("hit_token_cap")), 1)
                       for step in LIMIT_STEPS if step <= limit})
    notes: Dict[str, int] = {}
    for item in items:
        if item.get("grading_note"):
            notes[item["grading_note"]] = notes.get(item["grading_note"], 0) + 1
    result.update(thinking_in_answers=sum(1 for item in items if item.get("inline_think_tag")), empty_answers=summary.get("empty_answers"),
                  replies_with_thinking=summary.get("items_with_reasoning"), harness_notes=notes)
    scores = summary.get("scores")
    if report["state"] == "complete" and scores:
        score, total = scores[spec["metric"]], result["questions"]
        if spec.get("continuous"):  # a mean of scores between 0 and 1: its error comes from their spread
            mean = score["mean"]
            error = math.sqrt(sum((earned(item) - mean) ** 2 for item in report["items"]) / max(1, total - 1) / total)
            result.update(score=mean, passed=None, error=error, interval=[max(0.0, mean - 1.96 * error), min(1.0, mean + 1.96 * error)])
        else:
            result.update(score=score["rate"], passed=score["passed"], error=math.sqrt(score["rate"] * (1 - score["rate"]) / total),
                          interval=score.get("wilson_95") or wilson(score["passed"], total))
        result["counted"] = True
        result["remarks"] = remarks(result)
        if result["thinking_in_answers"] > THINKING_LEFT * result["questions"]:
            result["counted"] = False
    return result


def remarks(one: Mapping[str, Any]) -> List[str]:
    """What a reader has to know before trusting or comparing this score. Each line is a fact of this run."""
    said, questions = [], one["questions"]
    if one["thinking_in_answers"] > THINKING_LEFT * questions:
        said.append("NOT COUNTED: %d replies hold thinking text inside the answer, which the harness then grades as answer" % one["thinking_in_answers"])
    elif one["thinking_in_answers"]:
        said.append("%d replies hold thinking text inside the answer; the score can be off by that many questions" % one["thinking_in_answers"])
    if one.get("regrade") != "matches":
        said.append("the offline regrade %s" % (one.get("regrade") or "has not run"))
    if (one.get("cut_off") or 0) > CUT_OFF_MUCH * questions:
        said.append("%d of %d replies were cut off at %s tokens, so the reply limit may decide this score" % (one["cut_off"], questions, format(one["reply_limit"], ",")))
    if one["interval"][0] <= one["floor"] and one["floor"] > 0:
        said.append("not clearly above %s, which scores %.1f%%" % ("repeating any one of the eight answers" if one["component"] == "mrcr" else "guessing", 100 * one["floor"]))
    unread = sum(count for note, count in one["harness_notes"].items() if note in ("invalid_response_format", "no_response"))
    if unread:
        said.append("the harness could not read an answer in %d replies and counts them as wrong" % unread)
    if one.get("replies_with_thinking") == 0:
        said.append("no reply shows any thinking, although it was switched on")
    return said


def index_of(results: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """The mean of the measured categories, each the mean of its counted components. A missing component is never a zero."""
    counted = [one for one in results if one["counted"]]
    categories: Dict[str, Any] = {}
    for name in CATEGORIES:
        ones = [one for one in counted if one["category"] == name]
        if ones:
            value = sum(one["score"] for one in ones) / len(ones)
            # Each component's questions are an independent sample. This covers the choice of questions, not the noise between two runs.
            error = math.sqrt(sum(one["error"] ** 2 for one in ones)) / len(ones)
            categories[name] = {"value": round(100 * value, 1), "error": error, "components": [one["component"] for one in ones]}
    index: Dict[str, Any] = {"index": INDEX, "value": None, "interval": None,
                             "components_counted": [one["component"] for one in counted],
                             "components_missing": [one["component"] for one in results if not one["counted"]],
                             "categories_measured": len(categories), "categories": {}, "not_in_this_run": NOT_IN_THIS_RUN}
    if not categories:
        return index
    value = sum(one["value"] for one in categories.values()) / len(categories)
    error = 100 * math.sqrt(sum(one["error"] ** 2 for one in categories.values())) / len(categories)
    index.update(value=round(value, 1), interval=[round(max(0.0, value - 1.96 * error), 1), round(min(100.0, value + 1.96 * error), 1)],
                 complete=len(counted) == len(results),
                 categories={name: {"value": one["value"], "components": one["components"]} for name, one in categories.items()})
    return index


def projections(results: List[Mapping[str, Any]], tier: str) -> Dict[str, Any]:
    """Hours the other tiers would take for this model on this machine, at the tokens per question and the speed seen here."""
    hours: Dict[str, Any] = {}
    for other, panels in TIERS.items():
        total = 0.0
        for one in results:
            if not one.get("answered") or not one.get("wall_seconds") or one["component"] not in panels:
                total = float("nan")
                break
            total += one["wall_seconds"] / one["answered"] * len(lane.load_panel(panels[one["component"]])["item_ids"])
        if not math.isnan(total) and results:
            hours[other] = round(total / 3600, 2)
    return hours


def percent(value: Optional[float]) -> str:
    return "   -  " if value is None else "%5.1f%%" % (100 * value)


def duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    return "%d min" % round(seconds / 60) if seconds < 5400 else "%.1f h" % (seconds / 3600)


def text_report(summary: Mapping[str, Any]) -> str:
    index, setup = summary["index"], summary["setup"]
    lines = ["InferGrade capability index, experimental candidate (%s)" % index["index"], "",
             "Model     %s  (sha256 %s...)" % (setup["model"]["label"], setup["model"]["sha256"][:16]),
             "Machine   %s" % (", ".join("%s" % gpu["name"] for gpu in setup["machine"]["gpus"]) or setup["machine"].get("chip") or setup["machine"]["system"]),
             "Setup     tier %s · thinking on, the makers' sampler · seed %s · %d at once · cards %s · %s" % (
                 setup["tier"], setup["seed"], setup["slots"], setup["cards"] or "-", setup["runtime"]),
             "Runner    %s" % (setup["commit"] or "unknown"), ""]
    if index["value"] is None:
        lines.append("INDEX     no component has a score yet")
    else:
        lines.append("INDEX     %.1f   (95%% interval %.1f to %.1f)   %s" % (
            index["value"], index["interval"][0], index["interval"][1],
            "all components of this run" if index.get("complete") else "PARTIAL: missing " + ", ".join(index["components_missing"])))
        lines.append("          Mean of %d of the draft index's 4 categories, each the mean of its components:" % index["categories_measured"])
        for name, label in CATEGORIES.items():
            if name in index["categories"]:
                one = index["categories"][name]
                missing = [other for other in NOT_IN_THIS_RUN.get(name, [])]
                lines.append("            %-26s %5.1f   from %s%s" % (label, one["value"], ", ".join(COMPONENTS[part]["name"] for part in one["components"]),
                                                               "   (not in this run: %s)" % ", ".join(missing) if missing else ""))
            else:
                lines.append("            %-26s     -   not measured (%s)" % (label, ", ".join(NOT_IN_THIS_RUN.get(name, ["nothing ran"]))))
        lines.append("          Compare it only with an index from the same tier and the same components.")
    lines += ["", "%-10s %-26s %7s %15s %9s %8s %9s %8s %8s  %s" % ("component", "panel", "score", "95% interval", "questions", "cut off", "med.tok", "time", "tok/s", "state")]
    for one in summary["components"]:
        interval = "%4.1f to %4.1f" % (100 * one["interval"][0], 100 * one["interval"][1]) if one.get("interval") else "-"
        state = one["state"] if one["state"] != "complete" else "ok" if one.get("regrade") == "matches" else "ok, not regraded" if not one.get("regrade") else "ok, regrade %s" % one["regrade"]
        if one["state"] == "complete" and not one["counted"]:
            state = "NOT COUNTED, see below"
        if one.get("problem"):
            state = "refused: %s" % one["problem"]
        elif one["state"] == "incomplete":
            state = "no score: %s (%s of %d answered)" % (one.get("outcome"), one.get("answered", 0), one["questions"])
        lines.append("%-10s %-26s %7s %15s %9d %8s %9s %8s %8s  %s" % (
            one["name"], one["panel"], percent(one["score"]), interval, one["questions"],
            "-" if one.get("cut_off") is None else "%d" % one["cut_off"], one.get("median_tokens") or "-",
            duration(one.get("wall_seconds")), one.get("tokens_per_second") or "-", state))
    noted = [(one["name"], line) for one in summary["components"] for line in one.get("remarks", [])]
    if noted:
        lines += ["", "Read before using a score:"] + ["  %-10s %s" % pair for pair in noted]
    lines += ["", "Would a smaller reply limit have changed the score? Points earned by replies that ended within N tokens",
              "(right answers, or for MRCR the sum of its scores):"]
    for one in summary["components"]:
        if one.get("passed_within"):
            lines.append("  %-10s %s   (limit used: %s, cut off there: %s, points they earned: %s)" % (
                one["name"], "  ".join("%s: %g" % (step, count) for step, count in one["passed_within"].items()),
                format(one["reply_limit"], ","), one.get("cut_off"), "%g" % one.get("cut_off_and_passed", 0)))
    if summary.get("projected_hours"):
        lines += ["", "At the speed and reply lengths seen here, this model on this machine would need about: " +
                  ", ".join("%s %.1f h" % (name, hours) for name, hours in summary["projected_hours"].items())]
    lines += ["", "Read this as a candidate. One seed, so the interval covers the choice of questions and not the noise between runs.",
              "Scores belong to this model file, this sampler and this reply limit. A cut-off reply counts as the harness graded it.",
              "They are not comparable with published numbers: IFBench's authors run at temperature 0, and Inspect's MMLU-Pro uses",
              "no worked examples and another answer reader than the benchmark's authors.", ""]
    return "\n".join(lines)


def write_report(output: Path, setup: Mapping[str, Any], notes: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    results = [component_result(component, setup["panels"][component], output / "runs" / component, notes.get(component, {}))
               for component in COMPONENTS if component in setup["panels"]]
    summary = {"version": VERSION, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "setup": setup,
               "index": index_of(results), "components": results, "projected_hours": projections(results, setup["tier"])}
    write_json_atomic(str(output / "index-report.json"), summary)
    (output / "index-report.txt").write_text(text_report(summary), encoding="utf-8")
    return summary


# Commands ----------------------------------------------------------------------------------------------

def chosen(args: argparse.Namespace) -> Dict[str, str]:
    panels = TIERS[args.tier]
    names = [name.strip() for name in args.components.split(",")] if args.components else list(panels)
    unknown = [name for name in names if name not in panels]
    if unknown:
        raise IndexError_("unknown component: %s. There are: %s" % (", ".join(unknown), ", ".join(panels)))
    return {name: panels[name] for name in names}


def reply_limits(args: argparse.Namespace) -> Dict[str, int]:
    limits = {name: spec["reply"] for name, spec in COMPONENTS.items()}
    for entry in args.reply_limit or []:
        name, _, value = entry.partition("=")
        if name not in limits or not value.isdigit() or not 64 <= int(value) <= 65536:
            raise IndexError_("--reply-limit takes COMPONENT=TOKENS, for example ifbench=32768")
        limits[name] = int(value)
    return limits


def default_slots(kind: str, model: Mapping[str, Any]) -> int:
    """Questions at once when --slots is not given. Each one needs its own context, which costs memory beside the weights:
    a file of 16 GB or more leaves room for two on two 24 GB cards. Apple's GPUs gain nothing from more than one."""
    if kind != "cuda":
        return 1
    size = model.get("bytes") or (Path(model["path"]).expanduser().stat().st_size if model.get("path") and Path(model["path"]).expanduser().is_file() else 0)
    return 2 if size >= 16e9 else 4


def plan(args: argparse.Namespace) -> int:
    model, limits, kind = load_model(args.model), reply_limits(args), accelerator()
    slots = args.slots or default_slots(kind, model)
    print("%s, tier %s, on %s, %d question%s at once" % (model["label"], args.tier, kind, slots, "" if slots == 1 else "s"))
    print("%-10s %-26s %9s %11s %s" % ("component", "panel", "questions", "reply limit", "tokens, rough guess"))
    total = 0
    for component, panel in chosen(args).items():
        count = len(lane.load_panel(panel)["item_ids"])
        guess = count * min(COMPONENTS[component]["tokens_guess"], limits[component])
        total += guess
        print("%-10s %-26s %9d %11s %s" % (COMPONENTS[component]["name"], panel, count, format(limits[component], ","), format(guess, ",")))
    print("\nAbout %s tokens in all, if this model writes as much as the small models measured so far. At 500 tokens a second" % format(total, ","))
    print("that is %.1f hours. The quick tier measures the real figure and its report projects the other tiers." % (total / 500 / 3600))
    if not model.get("path"):
        print("Downloads: the model (%.1f GB), the pinned llama-server, and about 1.2 GB of benchmark tools on first use." % (model["bytes"] / 1e9))
    return 0


def run(args: argparse.Namespace) -> int:
    def say(text: str) -> None:
        print(text, flush=True)

    model, limits, kind, panels = load_model(args.model), reply_limits(args), accelerator(), chosen(args)
    slots = args.slots or default_slots(kind, model)
    cards = (args.cards or model["cards"]) if kind == "cuda" else None
    output = Path(args.output or "index-runs/%s-%s" % (model["label"], args.tier)).resolve()
    files = Path(args.files).resolve() if args.files else output.parent / "files"
    output.mkdir(parents=True, exist_ok=True)
    say("capability index: %s, tier %s, %s, %d at once -> %s" % (model["label"], args.tier, kind, slots, output))
    for harness in sorted({COMPONENTS[name]["harness"] for name in panels}):
        say("preparing %s" % harness)
        # A panel that pins its own data file has it fetched here: MRCR's is about 200 MB.
        own_data = tuple(panel for name, panel in panels.items() if COMPONENTS[name]["harness"] == harness and "sha256" in lane.load_panel(panel).get("dataset", {}))
        lane.prepare(lane.default_cache(), name=harness, panels=own_data)
    found = server_files(files, kind, args.server_binary, say)
    found["model"], found["model_sha256"] = model_file(model, files, say)
    setup = {"tier": args.tier, "panels": panels, "protocol": PROTOCOL, "seed": args.seed, "slots": slots, "cards": cards,
             "reply_limits": {name: limits[name] for name in panels}, "runtime": found["runtime"], "server_sha256": found["server_sha256"],
             "model": {"label": model["label"], "sha256": found["model_sha256"], "file": Path(found["model"]).name, "sampler": model["sampler"]},
             "machine": machine(kind), "commit": commit()}
    saved = output / "index-run.json"
    if saved.is_file():
        before = json.loads(saved.read_text(encoding="utf-8"))["setup"]
        same = ("tier", "seed", "slots", "cards", "server_sha256")
        if any(before.get(key) != setup[key] for key in same) or before["model"]["sha256"] != setup["model"]["sha256"] \
                or any(before["reply_limits"].get(name) not in (None, limit) for name, limit in setup["reply_limits"].items()):
            raise IndexError_("%s holds a run with another setup. Choose another --output, or the same options as before" % output)
        setup["panels"] = {**before["panels"], **panels}
        setup["reply_limits"] = {**before["reply_limits"], **setup["reply_limits"]}
    notes: Dict[str, Dict[str, Any]] = json.loads(saved.read_text(encoding="utf-8")).get("notes", {}) if saved.is_file() else {}
    write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
    started = time.monotonic()
    for number, (component, panel) in enumerate(panels.items(), 1):
        say("[%d of %d] %s, %s" % (number, len(panels), COMPONENTS[component]["name"], panel))
        request = request_for(component, panel, model, found, kind, slots, args.seed, limits[component], args.hours)
        notes[component] = run_component(output / "runs" / component, request, cards, say)
        write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
        summary = write_report(output, setup, notes)
        one = next(item for item in summary["components"] if item["component"] == component)
        say("   %s: %s" % (COMPONENTS[component]["name"], "score %s" % percent(one["score"]).strip() if one["score"] is not None
                           else "no score (%s)" % (one.get("problem") or one.get("outcome"))))
        if notes[component].get("outcome") in ("interrupted", "killed"):
            say("stopped. The same command continues.")
            return 3
    say("")
    say(text_report(summary))
    say("%s  (%s in this call)" % (output / "index-report.txt", duration(time.monotonic() - started)))
    return 0 if summary["index"].get("complete") else 2


def report(args: argparse.Namespace) -> int:
    output = Path(args.output).resolve()
    saved = output / "index-run.json"
    if not saved.is_file():
        raise IndexError_("there is no index run in %s" % output)
    run_record = json.loads(saved.read_text(encoding="utf-8"))
    print(text_report(write_report(output, run_record["setup"], run_record.get("notes", {}))))
    return 0


# Comparing models ----------------------------------------------------------------------------------------

def _grades(folder: Path, component: str) -> Dict[str, float]:
    report = json.loads((folder / "runs" / component / "report.json").read_text(encoding="utf-8"))
    metric = COMPONENTS[component]["metric"]
    def earned(item: Mapping[str, Any]) -> float:
        value = float((item.get("scores") or {}).get(metric, 0.0))
        return value if COMPONENTS[component].get("continuous") else float(value >= 1.0)

    return {str(item["item_id"]): earned(item) for item in report["items"]}


def difference(first: Path, second: Path, components: List[str]) -> Dict[str, Any]:
    """First minus second on the same questions, per component and for the index, with 95% intervals.

    Questions are paired, so what both models got right or wrong cancels out. The interval covers the choice of
    questions, not the noise between two runs of one model.
    """
    parts: Dict[str, Dict[str, Any]] = {}
    for component in components:
        a, b = _grades(first, component), _grades(second, component)
        if set(a) != set(b):
            raise IndexError_("the two runs did not ask the same %s questions" % COMPONENTS[component]["name"])
        deltas = [a[item] - b[item] for item in a]
        mean = sum(deltas) / len(deltas)
        variance = sum((delta - mean) ** 2 for delta in deltas) / max(1, len(deltas) - 1) / len(deltas)
        parts[component] = {"difference": mean, "error": math.sqrt(variance), "questions": len(deltas),
                            "only_first_right": sum(delta > 0 for delta in deltas), "only_second_right": sum(delta < 0 for delta in deltas)}
    categories: Dict[str, List[Dict[str, Any]]] = {}
    for component, part in parts.items():
        categories.setdefault(COMPONENTS[component]["category"], []).append(part)
    value = sum(sum(part["difference"] for part in ones) / len(ones) for ones in categories.values()) / len(categories)
    error = math.sqrt(sum(sum(part["error"] ** 2 for part in ones) / len(ones) ** 2 for ones in categories.values())) / len(categories)
    low, high = 100 * (value - 1.96 * error), 100 * (value + 1.96 * error)
    return {"index_difference": round(100 * value, 1), "interval": [round(low, 1), round(high, 1)],
            "verdict": "first is higher" if low > 0 else "second is higher" if high < 0 else "no clear difference",
            "components": {name: {**part, "difference": round(100 * part["difference"], 1),
                                  "interval": [round(100 * (part["difference"] - 1.96 * part["error"]), 1), round(100 * (part["difference"] + 1.96 * part["error"]), 1)]}
                           for name, part in parts.items()}}


def compare(args: argparse.Namespace) -> int:
    folders = [Path(name).resolve() for name in args.runs]
    summaries = []
    for folder in folders:
        if not (folder / "index-report.json").is_file():
            raise IndexError_("there is no index report in %s" % folder)
        summaries.append(json.loads((folder / "index-report.json").read_text(encoding="utf-8")))
    first = summaries[0]["setup"]
    for summary in summaries[1:]:
        for key, words in (("panels", "panels"), ("reply_limits", "reply limits"), ("protocol", "mode")):
            if summary["setup"].get(key) != first.get(key):
                raise IndexError_("these runs differ in their %s, so their scores cannot be set side by side" % words)
    components = [one["component"] for one in summaries[0]["components"]]
    usable = [name for name in components if all(next(one for one in summary["components"] if one["component"] == name)["counted"] for summary in summaries)]
    print("Capability index, tier %s. Scores in percent with 95%% intervals over the choice of questions.\n" % first["tier"])
    print("%-30s %-22s %s" % ("model", "index", "  ".join("%-22s" % COMPONENTS[name]["name"] for name in components)))
    for summary in sorted(summaries, key=lambda one: -(one["index"]["value"] or -1)):
        index = summary["index"]
        cells = []
        for name in components:
            one = next(item for item in summary["components"] if item["component"] == name)
            cells.append("%-22s" % ("%5.1f (%4.1f to %4.1f)%s" % (100 * one["score"], 100 * one["interval"][0], 100 * one["interval"][1], "" if one["counted"] else "*")
                                    if one["score"] is not None else "no score"))
        shown = "%5.1f (%4.1f to %4.1f)%s" % (index["value"], index["interval"][0], index["interval"][1], "" if index.get("complete") else " PARTIAL") if index["value"] is not None else "none"
        print("%-30s %-22s %s" % (summary["setup"]["model"]["label"][:30], shown, "  ".join(cells)))
    if len(usable) < len(components):
        print("\n* or no score: not counted in that model's index. Differences below use only: %s" % (", ".join(usable) or "nothing"))
    if not usable:
        return 2
    print("\nDifferences on the same questions (first minus second):")
    result = []
    for a in range(len(folders)):
        for b in range(a + 1, len(folders)):
            found = difference(folders[a], folders[b], usable)
            result.append({"first": summaries[a]["setup"]["model"]["label"], "second": summaries[b]["setup"]["model"]["label"], **found})
            print("  %s  vs  %s:  index %+.1f (%+.1f to %+.1f)  ->  %s" % (
                result[-1]["first"], result[-1]["second"], found["index_difference"], found["interval"][0], found["interval"][1],
                found["verdict"].replace("first", result[-1]["first"]).replace("second", result[-1]["second"])))
            for name, part in found["components"].items():
                print("      %-10s %+5.1f (%+.1f to %+.1f)   better for the first: %d, for the second: %d, of %d questions" % (
                    COMPONENTS[name]["name"], part["difference"], part["interval"][0], part["interval"][1], part["only_first_right"], part["only_second_right"], part["questions"]))
    print("\nOne seed each: a difference can also come from the noise between two runs of one model, which these intervals do not cover.")
    if args.json:
        write_json_atomic(args.json, {"version": VERSION, "tier": first["tier"], "components_used": usable, "pairs": result})
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True, help="One of: %s. Or a model JSON file." % ", ".join(sorted(MODELS)))
        sub.add_argument("--tier", choices=sorted(TIERS), default="quick")
        sub.add_argument("--components", help="Comma-separated, to run only some: %s" % ", ".join(COMPONENTS))
        sub.add_argument("--slots", type=int, choices=range(1, 9), metavar="1-8", help="Questions asked at once. Default on NVIDIA cards: 4, or 2 for a file of 16 GB or more. Otherwise 1.")
        sub.add_argument("--reply-limit", action="append", metavar="COMPONENT=TOKENS", help="Another reply limit for one component.")
        if name == "run":
            sub.add_argument("--output", help="Folder of this run. Default: index-runs/<model>-<tier>")
            sub.add_argument("--files", help="Folder for the model and the server. Default: beside the run folder.")
            sub.add_argument("--cards", help="NVIDIA cards to use, as nvidia-smi numbers them, such as 0 or 0,1. Default: the model's own.")
            sub.add_argument("--seed", type=int, default=1)
            sub.add_argument("--hours", type=float, default=12.0, help="Most hours for one component. Default 12.")
            sub.add_argument("--server-binary", help="A llama-server to use in place of the pinned one.")
    shown = commands.add_parser("report")
    shown.add_argument("--output", required=True)
    both = commands.add_parser("compare", help="Set the reports of several models side by side, with paired differences.")
    both.add_argument("runs", nargs="+", metavar="RUN", help="Folders of finished index runs with the same tier and limits.")
    both.add_argument("--json", help="Also write the differences to this file.")
    args = parser.parse_args(argv)
    try:
        return {"plan": plan, "run": run, "report": report, "compare": compare}[args.command](args)
    except (IndexError_, lane.HarnessError, packet.PacketError) as error:
        print("capability index: %s" % error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped. The same command continues.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
