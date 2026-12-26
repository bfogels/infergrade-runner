"""Inspect AI's command line and log format for the public benchmark lane.

Builds commands from Inspect's public options and reads its native JSON logs.
Contains no prompt, parser or scorer: inspect_evals supplies all three.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

PROVIDER = "local"  # openai-api/<provider>/<model> reads <PROVIDER>_BASE_URL and <PROVIDER>_API_KEY
# N is "no answer". Inspect keeps such items in the denominator as wrong, and so do we.
GRADES = {"C": 1.0, "I": 0.0, "N": 0.0}


def environment(base: str, home: Path, silent_seconds: int) -> Dict[str, str]:
    return {"LOCAL_BASE_URL": base, "LOCAL_API_KEY": "none", "HF_HOME": str(home / "hf"),
            # --timeout only ends Inspect's retries. Without this it waits 1800 seconds for the next bytes of a reply, whatever
            # was asked for. It limits a silence and not a reply's whole time, as EvalScope's timeout does.
            "INSPECT_HTTP_REQUEST_TIMEOUT": str(silent_seconds),
            "INSPECT_LOG_LEVEL": "warning"}


def _options(panel: Mapping[str, Any], logs: Path, at_once: int = 1) -> List[str]:
    # Saved after every reply, also on a large panel. A finished reply that a stop loses is asked again, and a run with
    # more such replies than stops is not counted. Rewriting the file costs a fraction of a second.
    return ["--log-dir", str(logs), "--log-buffer", "1", "--display", "none", "--max-connections", str(at_once),
            "--max-samples", str(at_once), "--max-retries", "2"]


def command(python: Path, panel: Mapping[str, Any], model: str, generation: Mapping[str, Any], logs: Path, at_once: int = 1) -> List[str]:
    """A first run, or a resume when an earlier log holds finished items. `at_once` is how many questions Inspect asks together."""
    earlier = latest_log(logs)
    if earlier:
        return [str(python), "-I", "-m", "inspect_ai", "eval-retry", str(earlier), *_options(panel, logs, at_once)]
    task = [str(python), "-I", "-m", "inspect_ai", "eval", panel["task"]]
    for name, value in sorted(panel["task_args"].items()):
        task += ["-T", "%s=%s" % (name, json.dumps(value))]
    return task + [
        "--sample-id", ",".join(map(str, panel["item_ids"])), "--model", "openai-api/%s/%s" % (PROVIDER, model),
        "--log-format", "json", *_options(panel, logs, at_once), "--temperature", str(generation["temperature"]),
        "--seed", str(generation["seed"]), "--max-tokens", str(generation["max_tokens"]),
        "--timeout", str(generation["timeout"]), "--extra-body", json.dumps(generation["extra_body"])]


def _read(path: Path) -> Dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def latest_log(logs: Path) -> Optional[Path]:
    """The log with the most finished items, newest first. A retry starts by copying them."""
    best: Tuple[int, str] = (0, "")
    for path in logs.glob("*.json") if logs.is_dir() else []:
        best = max(best, (len(_finished(_read(path))), path.name))
    return logs / best[1] if best[0] else None


def _finished(log: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [sample for sample in log.get("samples") or [] if (sample.get("output") or {}).get("choices")]


def progress(logs: Path) -> Tuple[int, int]:
    """(answered items, output tokens) saved so far."""
    path = latest_log(logs)
    samples = _finished(_read(path)) if path else []
    return len(samples), sum((sample["output"].get("usage") or {}).get("output_tokens") or 0 for sample in samples)


def item_digest(sample: Mapping[str, Any]) -> str:
    """Identity of the question, its choices and its answer key, as Inspect loaded them."""
    shown = {name: sample.get(name) for name in ("id", "input", "choices", "target")}
    return hashlib.sha256(json.dumps(shown, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def newest_status(logs: Path) -> Optional[str]:
    """Inspect can exit 0 after an evaluation that failed. Its log says so."""
    names = sorted(path.name for path in logs.glob("*.json")) if logs.is_dir() else []
    return _read(logs / names[-1]).get("status") if names else None


def settings_problem(path: Optional[Path], model: str, generation: Mapping[str, Any], also: Mapping[str, Any] = {}) -> Optional[str]:
    """Inspect also reads options from its environment, so compare what it says it used. `also` is what one benchmark sets on top."""
    used = (_read(path).get("eval") or {}) if path else {}
    wanted = {**{name: generation[name] for name in ("temperature", "seed", "max_tokens", "timeout", "extra_body")}, **also}
    config = {name: value for name, value in (used.get("model_generate_config") or {}).items()
              if value is not None and name not in ("max_connections", "max_retries")}
    if used.get("model") != "openai-api/%s/%s" % (PROVIDER, model) or config != wanted:
        return "harness_used_other_settings"
    return None


def saved_replies(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Question as sent -> replies as saved, for replaying a finished run.

    BBEH mini asks one question in two items, with two answer keys. Both replies count, in the order in which the harness asks.
    """
    log, replies = _read(path), {}  # type: Dict[str, Any], Dict[str, List[Dict[str, Any]]]
    order = {item: place for place, item in enumerate(((log.get("eval") or {}).get("dataset") or {}).get("sample_ids") or [])}
    for sample in sorted(_finished(log), key=lambda sample: order.get(sample["id"], len(order))):
        choice = sample["output"]["choices"][0]
        replies.setdefault(_text(sample["messages"][0]["content"]), []).append({
            "content": choice["message"].get("content") or "", "stop": choice.get("stop_reason"), "usage": sample["output"].get("usage") or {}})
    return replies


def _text(content: Any) -> str:
    return content if isinstance(content, str) else "".join(part.get("text") or "" for part in content or [])


def _asked_exactly(sample: Mapping[str, Any], sent_sha256: str) -> bool:
    """One question, one reply, and the question is byte for byte what plain Inspect sends for this item."""
    messages = sample.get("messages") or []
    return ([message.get("role") for message in messages] == ["user", "assistant"]
            and hashlib.sha256(_text(messages[0].get("content")).encode()).hexdigest() == sent_sha256)


def entries(path: Optional[Path], panel: Mapping[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
    """Finished items by panel position. Raises ValueError if any is not the pinned item."""
    positions = {item: index for index, item in enumerate(panel["item_ids"])}
    found: Dict[int, List[Dict[str, Any]]] = {}
    for sample in _finished(_read(path)) if path else []:
        if sample["id"] not in positions:
            raise ValueError("the harness recorded items that were never scheduled")
        index = positions[sample["id"]]
        if item_digest(sample) != panel["item_sha256"][index]:
            raise ValueError("saved reply for item %s does not answer the pinned question" % sample["id"])
        if not _asked_exactly(sample, panel["sent_sha256"][index]):
            raise ValueError("item %s was not asked as the benchmark asks it" % sample["id"])
        output, messages = sample["output"], sample.get("messages") or []
        choice = output["choices"][0]
        content = choice["message"].get("content")
        if not messages or messages[-1].get("content") != content:
            raise ValueError("the saved grade for item %s is for a different reply" % sample["id"])
        usage, scores = output.get("usage") or {}, list((sample.get("scores") or {}).values())
        grade = GRADES.get(scores[0].get("value")) if len(scores) == 1 and isinstance(scores[0].get("value"), str) else None
        found.setdefault(index, []).append({
            "content": content or "", "stop": choice.get("stop_reason"), "seconds": output.get("time"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "error": sample.get("error") or output.get("error"), "scores": None if grade is None else {"correct": grade},
            "grading_note": scores[0].get("reason") if scores else None})
    return found
