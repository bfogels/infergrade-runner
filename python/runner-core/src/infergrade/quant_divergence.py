"""Experimental: how far a quant's next-token probabilities move from a reference file of the same model.

Three steps, each a subcommand of ``python -m infergrade.quant_divergence``:

- ``reference`` runs llama.cpp's ``llama-perplexity`` once on the reference file and saves its token
  probabilities for a text you supply, with a small identity file beside them;
- ``compare`` runs the same tool on another quant against those saved probabilities and writes one record;
- ``read`` validates records and prints them side by side. It runs nothing.

The numbers are llama.cpp's own (``--kl-divergence``). This module adds identity, refusal and a stable record;
it does not compute divergence itself. Not a Runner contract, schema, capability score or Hub upload.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

FORMAT = "infergrade.experimental.quant_divergence.v0"
REFERENCE_FORMAT = "infergrade.experimental.quant_divergence_reference.v0"
TOOL = "llama-perplexity"
LOGITS_MAGIC = b"_logits_"
DEFAULT_CONTEXT_TOKENS = 512
DEFAULT_CHUNKS = 16
MIN_SCORED_TOKENS = 100  # llama-perplexity prints no summary statistics below this
MAX_CONTEXT_TOKENS = 32768
MAX_CHUNKS = 4096
MAX_RECORD_BYTES = 256 * 1024
DEFAULT_TIMEOUT_S = 4 * 60 * 60
QUALITY = "Answer quality unknown."
SCOPE = (
    "Each row compares one file with the reference file on the same text, token by token.",
    "Rows are comparable only inside one group: same reference file, text, settings and tool build.",
    "Same top token is how often both files ranked the same next token first.",
    "KL divergence is measured from the reference to the file, in nats per token; 0 means identical.",
    "The reference is itself a quant unless you chose a full-precision file. Nothing here ranks models "
    "or predicts task scores.",
)

# llama-perplexity reports these and keeps going; a result produced after any of them is not trusted.
_TOOL_REFUSALS = (
    ("inconsistent vocabulary", "vocabulary_mismatch"),
    ("has been computed with", "context_mismatch"),
    ("does not look like a file containing log-probabilities", "reference_unreadable"),
    ("failed reading", "reference_truncated"),
    ("failed to decode", "decode_failed"),
    ("failed to open", "reference_unreadable"),
)
_NUMBER = r"([-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?))"  # nan and inf parse, then are refused
_PAIR = _NUMBER + r"\s*\S+\s*" + _NUMBER  # value, the tool's plus-minus sign, uncertainty
_SUMMARY_PATTERNS = {
    "perplexity_candidate": r"Mean PPL\(Q\)\s*:\s*" + _PAIR,
    "perplexity_reference": r"Mean PPL\(base\)\s*:\s*" + _PAIR,
    "perplexity_log_ratio": r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*" + _PAIR,
    "kld_mean": r"Mean\s+KLD:\s*" + _PAIR,
    "probability_shift_rms_pct": r"RMS \S+p\s*:\s*" + _PAIR,
    "same_top_token_pct": r"Same top p:\s*" + _PAIR,
}
_SINGLE_PATTERNS = {
    "kld_max": r"Maximum KLD:\s*" + _NUMBER,
    "kld_p999": r"99\.9%\s+KLD:\s*" + _NUMBER,
    "kld_p99": r"99\.0%\s+KLD:\s*" + _NUMBER,
    "kld_p95": r"95\.0%\s+KLD:\s*" + _NUMBER,
    "kld_p90": r"90\.0%\s+KLD:\s*" + _NUMBER,
    "kld_median": r"Median\s+KLD:\s*" + _NUMBER,
}
_SHA = re.compile(r"[0-9a-f]{64}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ._+()-]{0,119}")


class DivergenceError(Exception):
    """A refusal with a stable reason code and a plain sentence."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def sha256_file(path: str) -> Tuple[str, int]:
    """Stream a file once; returns (sha256, size in bytes)."""
    digest = hashlib.sha256()
    total = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def scored_tokens(context_tokens: int, chunks: int) -> int:
    """Tokens llama-perplexity scores: the second half of every chunk, minus one."""
    return chunks * (context_tokens - 1 - context_tokens // 2)


def read_logits_header(path: str) -> Dict[str, Any]:
    """Read the identity of a llama-perplexity probabilities file and check that the file is complete.

    Layout (little-endian): ``_logits_``, uint32 context, int32 vocabulary, int32 chunks, the evaluated token
    ids, then one uint16 row of ``2 * ((vocabulary + 1) // 2) + 4`` values per scored token.
    """
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as handle:
            head = handle.read(20)
            if len(head) != 20 or head[:8] != LOGITS_MAGIC:
                raise DivergenceError("reference_unreadable", "The reference file is not a llama-perplexity "
                                                               "probabilities file")
            context, vocabulary, chunks = struct.unpack("<Iii", head[8:])
            if not (2 <= context <= MAX_CONTEXT_TOKENS and 1 <= chunks <= MAX_CHUNKS and 1 <= vocabulary <= 10 ** 7):
                raise DivergenceError("reference_unreadable", "The reference file header is implausible")
            token_bytes = context * chunks * 4
            digest = hashlib.sha256()
            remaining = token_bytes
            while remaining:
                block = handle.read(min(remaining, 1024 * 1024))
                if not block:
                    raise DivergenceError("reference_truncated", "The reference file ends inside its token list")
                digest.update(block)
                remaining -= len(block)
    except OSError as exc:
        raise DivergenceError("reference_unreadable", "Cannot read the reference file (%s)" % exc.__class__.__name__)
    scored = scored_tokens(context, chunks)
    expected = 20 + token_bytes + scored * (2 * ((vocabulary + 1) // 2) + 4) * 2
    if size != expected:
        raise DivergenceError("reference_truncated", "The reference file is %d bytes; its header implies %d"
                              % (size, expected))
    return {"context_tokens": context, "vocabulary_size": vocabulary, "chunks": chunks, "scored_tokens": scored,
            "tokens_sha256": digest.hexdigest(), "size_bytes": size}


def parse_divergence_output(text: str) -> Dict[str, float]:
    """Extract llama-perplexity's divergence summary, refusing output the tool itself flagged as unsound."""
    for marker, reason in _TOOL_REFUSALS:
        if marker in text:
            raise DivergenceError(reason, "llama-perplexity reported: %s" % marker)
    values: Dict[str, float] = {}
    for name, pattern in _SUMMARY_PATTERNS.items():
        match = re.search(pattern, text)
        if not match:
            raise DivergenceError("summary_missing", "llama-perplexity printed no '%s' summary line" % name)
        values[name] = float(match.group(1))
        values[name + "_uncertainty"] = float(match.group(2))
    for name, pattern in _SINGLE_PATTERNS.items():
        match = re.search(pattern, text)
        if not match:
            raise DivergenceError("summary_missing", "llama-perplexity printed no '%s' summary line" % name)
        values[name] = float(match.group(1))
    if not all(math.isfinite(v) for v in values.values()):
        raise DivergenceError("summary_not_finite", "llama-perplexity printed a non-finite statistic")
    if not 0.0 <= values["same_top_token_pct"] <= 100.0 or values["perplexity_candidate"] <= 0:
        raise DivergenceError("summary_out_of_range", "llama-perplexity printed a statistic outside its range")
    return values


def _reference_key(reference_sha: str, corpus_sha: str, logits: Dict[str, Any], binary_sha: str,
                   gpu_layers: Optional[int]) -> str:
    """One digest over everything that must match for two records to share a table."""
    payload = json.dumps({"reference": reference_sha, "corpus": corpus_sha, "tokens": logits["tokens_sha256"],
                          "context": logits["context_tokens"], "chunks": logits["chunks"],
                          "vocabulary": logits["vocabulary_size"], "binary": binary_sha, "gpu_layers": gpu_layers},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _label(value: Optional[str], path: str) -> str:
    label = value if value is not None else os.path.basename(path)
    if not _LABEL.fullmatch(label):
        raise DivergenceError("label_invalid", "Use --label with letters, digits, spaces and . _ + ( ) - only "
                                                "(at most 120 characters)")
    return label


def _resolve_tool(explicit: Optional[str]) -> str:
    path = explicit or shutil.which(TOOL)
    if not path or not os.path.isfile(path):
        raise DivergenceError("tool_missing", "Cannot find %s; pass --perplexity-path" % TOOL)
    return path


def _run_tool(command: List[str], timeout_s: float) -> Tuple[str, float]:
    """Run llama-perplexity; returns its combined output and wall-clock seconds."""
    started = time.monotonic()
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout_s,
                              check=False)
    except subprocess.TimeoutExpired:
        raise DivergenceError("tool_timeout", "%s did not finish within %d s" % (TOOL, int(timeout_s)))
    except OSError as exc:
        raise DivergenceError("tool_failed", "Cannot run %s (%s)" % (TOOL, exc.__class__.__name__))
    text = done.stdout.decode("utf-8", errors="replace")
    if done.returncode != 0:
        tail = " | ".join(line.strip() for line in text.strip().splitlines()[-3:])
        raise DivergenceError("tool_failed", "%s exited with status %d: %s" % (TOOL, done.returncode, tail[:400]))
    return text, time.monotonic() - started


def _settings(command: List[str], gpu_layers: Optional[int]) -> List[str]:
    return command + (["-ngl", str(gpu_layers)] if gpu_layers is not None else [])


def save_reference(model: str, corpus: str, out: str, context_tokens: int = DEFAULT_CONTEXT_TOKENS,
                   chunks: int = DEFAULT_CHUNKS, perplexity_path: Optional[str] = None,
                   gpu_layers: Optional[int] = None, label: Optional[str] = None, synthetic: bool = False,
                   timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    """Save the reference file's token probabilities and return the identity written beside them."""
    if not 16 <= context_tokens <= MAX_CONTEXT_TOKENS or not 1 <= chunks <= MAX_CHUNKS:
        raise DivergenceError("settings_invalid", "--context must be 16..%d and --chunks 1..%d"
                              % (MAX_CONTEXT_TOKENS, MAX_CHUNKS))
    if scored_tokens(context_tokens, chunks) < MIN_SCORED_TOKENS:
        raise DivergenceError("settings_invalid", "These settings score fewer than %d tokens" % MIN_SCORED_TOKENS)
    if os.path.exists(out) or os.path.exists(out + ".json"):
        raise DivergenceError("output_exists", "The output already exists; choose a new --out")
    reference_label = _label(label, model)
    tool = _resolve_tool(perplexity_path)
    try:
        reference_sha, reference_size = sha256_file(model)
        corpus_sha, corpus_size = sha256_file(corpus)
        binary_sha, _ = sha256_file(tool)
    except OSError as exc:
        raise DivergenceError("input_unreadable", "Cannot read an input file (%s)" % exc.__class__.__name__)
    command = _settings([tool, "-m", model, "-f", corpus, "--kl-divergence-base", out, "-c", str(context_tokens),
                         "--chunks", str(chunks)], gpu_layers)
    try:
        _, duration = _run_tool(command, timeout_s)
        if not os.path.isfile(out):
            raise DivergenceError("text_too_short", "%s saved no probabilities; the text is probably shorter than "
                                  "two chunks of %d tokens" % (TOOL, context_tokens))
        logits = read_logits_header(out)
        if logits["context_tokens"] != context_tokens or logits["chunks"] != chunks:
            raise DivergenceError("text_too_short", "The text gave %d chunks of %d tokens, not the %d of %d "
                                  "requested; use a longer text or fewer chunks"
                                  % (logits["chunks"], logits["context_tokens"], chunks, context_tokens))
        logits_sha, _ = sha256_file(out)
    except DivergenceError:
        if os.path.isfile(out):
            os.remove(out)  # never leave a partial reference that a later compare could pick up
        raise
    identity = {
        "format": REFERENCE_FORMAT,
        "synthetic": bool(synthetic),
        "reference": {"label": reference_label, "sha256": reference_sha, "size_bytes": reference_size},
        "corpus": {"sha256": corpus_sha, "size_bytes": corpus_size},
        "settings": {"context_tokens": context_tokens, "chunks": chunks, "gpu_layers": gpu_layers},
        "runtime": {"tool": TOOL, "binary_sha256": binary_sha},
        "logits": dict(logits, sha256=logits_sha),
        "reference_key": _reference_key(reference_sha, corpus_sha, logits, binary_sha, gpu_layers),
        "duration_s": round(duration, 3),
    }
    _write_json(out + ".json", identity)
    return identity


def _load_json(path: str, what: str) -> Dict[str, Any]:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_RECORD_BYTES + 1)
    except OSError as exc:
        raise DivergenceError("input_unreadable", "Cannot read the %s (%s)" % (what, exc.__class__.__name__))
    if len(raw) > MAX_RECORD_BYTES:
        raise DivergenceError("record_invalid", "The %s is larger than %d bytes" % (what, MAX_RECORD_BYTES))
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise DivergenceError("record_invalid", "The %s is not valid JSON" % what)
    if not isinstance(value, dict):
        raise DivergenceError("record_invalid", "The %s is not a JSON object" % what)
    return value


def _write_json(path: str, value: Dict[str, Any]) -> None:
    with open(path, "x", encoding="ascii") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_reference(logits_path: str) -> Dict[str, Any]:
    """Load a reference identity and prove the probabilities file beside it is still the one it describes."""
    identity = _load_json(logits_path + ".json", "reference identity")
    _check_identity(identity)
    header = read_logits_header(logits_path)
    try:
        logits_sha, _ = sha256_file(logits_path)
    except OSError as exc:
        raise DivergenceError("reference_unreadable", "Cannot read the reference file (%s)" % exc.__class__.__name__)
    if dict(header, sha256=logits_sha) != identity["logits"]:
        raise DivergenceError("reference_changed", "The reference file no longer matches its identity file")
    return identity


def compare(reference_logits: str, model: str, out: str, perplexity_path: Optional[str] = None,
            label: Optional[str] = None, timeout_s: float = DEFAULT_TIMEOUT_S) -> Dict[str, Any]:
    """Measure one file against a saved reference and return the record written to ``out``."""
    if os.path.exists(out):
        raise DivergenceError("output_exists", "The output already exists; choose a new --out")
    candidate_label = _label(label, model)
    identity = load_reference(reference_logits)
    tool = _resolve_tool(perplexity_path)
    try:
        candidate_sha, candidate_size = sha256_file(model)
        binary_sha, _ = sha256_file(tool)
    except OSError as exc:
        raise DivergenceError("input_unreadable", "Cannot read an input file (%s)" % exc.__class__.__name__)
    if binary_sha != identity["runtime"]["binary_sha256"]:
        raise DivergenceError("tool_changed", "This %s is not the build that saved the reference" % TOOL)
    settings = identity["settings"]
    command = _settings([tool, "-m", model, "--kl-divergence-base", reference_logits, "--kl-divergence",
                         "-c", str(settings["context_tokens"])], settings["gpu_layers"])
    text, duration = _run_tool(command, timeout_s)
    stats = parse_divergence_output(text)
    record = {
        "format": FORMAT,
        "synthetic": identity["synthetic"],
        "reference_key": identity["reference_key"],
        "reference": identity["reference"],
        "corpus": identity["corpus"],
        "settings": settings,
        "runtime": identity["runtime"],
        "candidate": {"label": candidate_label, "sha256": candidate_sha, "size_bytes": candidate_size},
        "role": "self_control" if candidate_sha == identity["reference"]["sha256"] else "candidate",
        "scored_tokens": identity["logits"]["scored_tokens"],
        "statistics": stats,
        "duration_s": round(duration, 3),
    }
    validate_record(record)
    _write_json(out, record)
    return record


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DivergenceError("record_invalid", message)


def _exact_keys(value: Any, keys: Tuple[str, ...], where: str) -> None:
    _require(isinstance(value, dict), "%s must be an object" % where)
    _require(set(value) == set(keys), "%s must have exactly the fields: %s" % (where, ", ".join(sorted(keys))))


def _is_int(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def _check_file(value: Any, where: str, labelled: bool = True) -> None:
    _exact_keys(value, ("label", "sha256", "size_bytes") if labelled else ("sha256", "size_bytes"), where)
    _require(isinstance(value["sha256"], str) and bool(_SHA.fullmatch(value["sha256"])),
             "%s.sha256 must be 64 lowercase hex characters" % where)
    _require(_is_int(value["size_bytes"], 1, 10 ** 15), "%s.size_bytes must be a positive integer" % where)
    if labelled:
        _require(isinstance(value["label"], str) and bool(_LABEL.fullmatch(value["label"])),
                 "%s.label is not a plain display label" % where)


def _check_shared(value: Dict[str, Any]) -> None:
    _require(isinstance(value.get("synthetic"), bool), "synthetic must be true or false")
    _check_file(value.get("reference"), "reference")
    _check_file(value.get("corpus"), "corpus", labelled=False)
    _exact_keys(value.get("settings"), ("context_tokens", "chunks", "gpu_layers"), "settings")
    settings = value["settings"]
    _require(_is_int(settings["context_tokens"], 16, MAX_CONTEXT_TOKENS) and _is_int(settings["chunks"], 1, MAX_CHUNKS),
             "settings are out of range")
    _require(settings["gpu_layers"] is None or _is_int(settings["gpu_layers"], 0, 10 ** 6),
             "settings.gpu_layers must be null or a non-negative integer")
    _exact_keys(value.get("runtime"), ("tool", "binary_sha256"), "runtime")
    _require(value["runtime"]["tool"] == TOOL and isinstance(value["runtime"]["binary_sha256"], str)
             and bool(_SHA.fullmatch(value["runtime"]["binary_sha256"])), "runtime is not a %s identity" % TOOL)
    _require(isinstance(value.get("reference_key"), str) and bool(_SHA.fullmatch(value["reference_key"])),
             "reference_key must be 64 lowercase hex characters")
    duration = value.get("duration_s")
    _require(isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration)
             and duration >= 0, "duration_s must be a non-negative number")


def _check_identity(identity: Dict[str, Any]) -> None:
    _exact_keys(identity, ("format", "synthetic", "reference", "corpus", "settings", "runtime", "logits",
                           "reference_key", "duration_s"), "reference identity")
    _require(identity["format"] == REFERENCE_FORMAT, "reference identity format must be %s" % REFERENCE_FORMAT)
    _check_shared(identity)
    logits = identity["logits"]
    _exact_keys(logits, ("context_tokens", "vocabulary_size", "chunks", "scored_tokens", "tokens_sha256",
                         "size_bytes", "sha256"), "logits")
    _require(all(isinstance(logits[k], str) and bool(_SHA.fullmatch(logits[k])) for k in ("tokens_sha256", "sha256")),
             "logits digests must be 64 lowercase hex characters")
    _require(all(_is_int(logits[k], 1, 10 ** 15) for k in ("context_tokens", "vocabulary_size", "chunks",
                                                         "scored_tokens", "size_bytes")),
             "logits counts must be positive integers")
    expected = _reference_key(identity["reference"]["sha256"], identity["corpus"]["sha256"], logits,
                              identity["runtime"]["binary_sha256"], identity["settings"]["gpu_layers"])
    _require(identity["reference_key"] == expected, "reference_key does not match the identity it summarizes")


def validate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Check one comparison record completely; unknown fields are rejected."""
    _require(record.get("format") != REFERENCE_FORMAT, "this is a reference identity file, not a comparison record")
    _exact_keys(record, ("format", "synthetic", "reference_key", "reference", "corpus", "settings", "runtime",
                         "candidate", "role", "scored_tokens", "statistics", "duration_s"), "record")
    _require(record["format"] == FORMAT, "format must be %s" % FORMAT)
    _check_shared(record)
    _check_file(record["candidate"], "candidate")
    same_file = record["candidate"]["sha256"] == record["reference"]["sha256"]
    _require(record["role"] == ("self_control" if same_file else "candidate"),
             "role must be self_control exactly when the file is the reference file")
    settings = record["settings"]
    _require(record["scored_tokens"] == scored_tokens(settings["context_tokens"], settings["chunks"])
             and record["scored_tokens"] >= MIN_SCORED_TOKENS, "scored_tokens does not follow from the settings")
    names = list(_SINGLE_PATTERNS) + [n + s for n in _SUMMARY_PATTERNS for s in ("", "_uncertainty")]
    stats = record["statistics"]
    _exact_keys(stats, tuple(names), "statistics")
    _require(all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                 for v in stats.values()), "statistics must be finite numbers")
    _require(0.0 <= stats["same_top_token_pct"] <= 100.0, "same_top_token_pct must be 0..100")
    _require(stats["perplexity_candidate"] > 0 and stats["perplexity_reference"] > 0, "perplexities must be positive")
    return record


def group_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group validated records by reference key; one file appears once per group."""
    groups: Dict[str, Dict[str, Any]] = {}
    for record in records:
        group = groups.setdefault(record["reference_key"], {
            "reference_key": record["reference_key"], "synthetic": record["synthetic"],
            "reference": record["reference"], "corpus": record["corpus"], "settings": record["settings"],
            "runtime": record["runtime"], "scored_tokens": record["scored_tokens"], "rows": []})
        shared = ("synthetic", "reference", "corpus", "settings", "runtime", "scored_tokens")
        _require(all(group[k] == record[k] for k in shared), "records share a reference_key but disagree about it")
        _require(all(row["candidate"]["sha256"] != record["candidate"]["sha256"] for row in group["rows"]),
                 "the same file appears twice against one reference")
        group["rows"].append({"candidate": record["candidate"], "role": record["role"],
                              "statistics": record["statistics"], "duration_s": record["duration_s"]})
    ordered = sorted(groups.values(), key=lambda g: g["reference_key"])
    for group in ordered:
        group["rows"].sort(key=lambda row: (-row["candidate"]["size_bytes"], row["candidate"]["sha256"]))
        group["self_control_recorded"] = any(row["role"] == "self_control" for row in group["rows"])
    return ordered


def derive(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate records and return the grouped view that ``read --json`` prints."""
    return {"format": FORMAT, "groups": group_records([validate_record(r) for r in records]),
            "scope": list(SCOPE), "quality": QUALITY}


def render(result: Dict[str, Any]) -> str:
    """Plain-text tables, one per reference group."""
    lines: List[str] = []
    for group in result["groups"]:
        tag = " [synthetic]" if group["synthetic"] else ""
        settings = group["settings"]
        lines.append("Reference: %s (sha256 %s), %d scored tokens in %d chunks of %d%s"
                     % (group["reference"]["label"], group["reference"]["sha256"][:16], group["scored_tokens"],
                        settings["chunks"], settings["context_tokens"], tag))
        lines.append("  %-40s %9s %14s %20s %10s %10s %10s" % ("File", "Size GiB", "Same top token", "Mean KLD",
                                                               "Median", "99%", "Max"))
        for row in group["rows"]:
            stats = row["statistics"]
            name = row["candidate"]["label"] + (" (reference itself)" if row["role"] == "self_control" else "")
            lines.append("  %-40s %9.2f %13.2f%% %11.6f +/- %.6f %10.6f %10.6f %10.6f"
                         % (name[:40], row["candidate"]["size_bytes"] / float(1024 ** 3), stats["same_top_token_pct"],
                            stats["kld_mean"], stats["kld_mean_uncertainty"], stats["kld_median"], stats["kld_p99"],
                            stats["kld_max"]))
        if group["self_control_recorded"]:
            lines.append("  The row marked (reference itself) is the floor of this method: the saved reference "
                         "probabilities are stored at reduced precision.")
        else:
            lines.append("  No self-comparison was recorded, so the floor of this method on this reference is "
                         "unknown. Run compare on the reference file itself.")
        if group["synthetic"]:
            lines.append("  Synthetic check, not a measurement.")
        lines.append("")
    if not result["groups"]:
        lines.extend(["No records.", ""])
    lines.append("How to read this:")
    lines.extend("- " + line for line in result["scope"])
    lines.append(result["quality"])
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m infergrade.quant_divergence",
        description="[experimental] How far a quant's next-token probabilities move from a reference file of the "
                    "same model, measured by llama-perplexity on a text you supply. Local; nothing is uploaded.")
    commands = parser.add_subparsers(dest="command")
    commands.required = True
    ref = commands.add_parser("reference", help="save the reference file's token probabilities")
    ref.add_argument("--model", required=True, help="reference GGUF file (ideally the highest-precision one)")
    ref.add_argument("--corpus", required=True, help="plain-text file to evaluate")
    ref.add_argument("--out", required=True, help="probabilities file to create; an identity file is written "
                                                  "beside it as OUT.json")
    ref.add_argument("--context", type=int, default=DEFAULT_CONTEXT_TOKENS, help="tokens per chunk (default %d)"
                                                                                 % DEFAULT_CONTEXT_TOKENS)
    ref.add_argument("--chunks", type=int, default=DEFAULT_CHUNKS, help="chunks to evaluate (default %d)"
                                                                        % DEFAULT_CHUNKS)
    ref.add_argument("--gpu-layers", type=int, help="layers to offload; reused for every comparison")
    ref.add_argument("--synthetic", action="store_true", help="mark invented values (tests and controls)")
    cmp_parser = commands.add_parser("compare", help="measure one file against a saved reference")
    cmp_parser.add_argument("--reference", required=True, help="probabilities file saved by 'reference'")
    cmp_parser.add_argument("--model", required=True, help="GGUF file to measure")
    cmp_parser.add_argument("--out", required=True, help="record to create (JSON)")
    for sub in (ref, cmp_parser):
        sub.add_argument("--label", help="display name for the model file (default: its file name)")
        sub.add_argument("--perplexity-path", help="path to %s (default: found on PATH)" % TOOL)
        sub.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S, help=argparse.SUPPRESS)
    reader = commands.add_parser("read", help="validate records and print them side by side")
    reader.add_argument("records", nargs="+", help="records written by 'compare'")
    reader.add_argument("--json", action="store_true", help="print the grouped result as JSON")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Exit 0 when a result was written or printed, 2 on a refusal or invalid input."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "reference":
            identity = save_reference(args.model, args.corpus, args.out, args.context, args.chunks,
                                      args.perplexity_path, args.gpu_layers, args.label, args.synthetic,
                                      args.timeout_s)
            print("Saved reference probabilities for %s: %d scored tokens, %.2f GiB. Next: compare the reference "
                  "file itself, then each quant."
                  % (identity["reference"]["label"], identity["logits"]["scored_tokens"],
                     identity["logits"]["size_bytes"] / float(1024 ** 3)))
        elif args.command == "compare":
            record = compare(args.reference, args.model, args.out, args.perplexity_path, args.label, args.timeout_s)
            print(render(derive([record])))
        else:
            result = derive([_load_json(path, "record") for path in args.records])
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if args.json else render(result))
    except DivergenceError as exc:
        print("Refused (%s): %s. Nothing was written." % (exc.reason, exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
