"""Experimental, offline: compare models. Which model or quant feels faster for document chat on this machine?

Reads one local session of raw document-chat waits for Model A and, optionally, Model B and prints a short,
plain-language comparison. Each is an exact model or quant file identified by sha256; Model A and Model B may be
different models or two quants of one model. Labels are display names only and are never parsed. It never loads a
model, runs a measurement, reads prompts or answers, or contacts a service. Answer quality is always reported as
unknown.

    python -m infergrade.file_choice SESSION.json [--json]

Exit status: 0 result printed (including "no verdict"), 2 invalid or unreadable input.
The input format is what the checks below accept. tests/test_file_choice.py builds complete sessions.
"""
import argparse
from fractions import Fraction
import json
import math
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Tuple

FORMAT = "infergrade.experimental.document_chat_timings.v0"
MAX_BYTES = 1 << 20
MIN_BLOCKS = 3
MAX_SECONDS = 3600.0
STEPS = ("load", "first_question", "follow_up", "follow_up_fresh")
COMPARED = ("first_question", "follow_up")
STEP_NAMES = {"load": "Load (separate)", "first_question": "First question", "follow_up": "Follow-up",
              "follow_up_fresh": "Fresh follow-up"}
STEP_WAITS = {"load": "load", "first_question": "first-question", "follow_up": "follow-up",
              "follow_up_fresh": "fresh follow-up"}
STATUSES = ("measured", "deferred", "failed")
FILE_REASONS = ("memory_pressure", "load_failed", "interrupted", "other")
WITHHELD = ("timeout", "no_visible_text", "count_mismatch", "failed")
REQUIRED_CONDITIONS = ("machine", "runtime", "backend", "context_tokens", "workload", "generation")
OPTIONAL_CONDITIONS = ("template",)
SAFE = re.compile(r"[A-Za-z0-9 ._+()\-]{1,64}")
LABEL = re.compile(r"[A-Za-z0-9 ._+()\-]{1,60}")
SHA256 = re.compile(r"[0-9a-f]{64}")
QUALITY = "Answer quality unknown: these are waits only, not a judgment of the answers."
PROVENANCE = "Read from one local session file. Not independently verified."
# Display threshold, fixed before any real two-model session. A provisional display choice, not measured perception:
# a model is called sooner on a step only when it was sooner in every matched block and the median paired saving is
# at least max(DISPLAY_MIN_S, DISPLAY_FRACTION * the slower model's median wait on those blocks). Waits are compared
# as the exact decimals recorded, so a saving that equals the threshold meets it.
DISPLAY_MIN_S = Fraction(1, 10)
DISPLAY_FRACTION = Fraction(1, 10)
DISPLAY_RULE = ("Display threshold: sooner in every block, by a median of at least 0.1 s or 10% of the slower model's "
                "median.", "It is a provisional display choice, not a measured limit of what people notice.")


class InputError(ValueError):
    """The session file is not a valid v0 document-chat timing session. Nothing is reported."""


def _reject(where: str, problem: str) -> None:
    raise InputError("%s: %s" % (where, problem))


def _name(key: Any) -> str:
    """Echo a field name only when it is a plain identifier; never repeat untrusted text."""
    return repr(key) if isinstance(key, str) and re.fullmatch(r"[A-Za-z0-9_]{1,40}", key) else "(unprintable name)"


def _pairs(items: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in items:
        if key in out:
            raise InputError("duplicate key %s" % _name(key))
        out[key] = value
    return out


def _constant(name: str) -> None:
    raise InputError("non-finite number %s is not allowed" % name)


def load(raw: bytes) -> Dict[str, Any]:
    """Strict JSON: size cap, UTF-8, no duplicate keys, no NaN/Infinity, object at the top level."""
    if len(raw) > MAX_BYTES:
        raise InputError("the session file is larger than 1 MiB")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except InputError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise InputError("the session file is not valid UTF-8 JSON") from None
    if not isinstance(data, dict):
        raise InputError("the session must be a JSON object")
    return data


def _only(obj: Any, where: str, required: Tuple[str, ...], optional: Tuple[str, ...] = ()) -> Dict[str, Any]:
    if not isinstance(obj, dict):
        _reject(where, "must be an object")
    for key in obj:
        if key not in required and key not in optional:
            _reject(where, "unknown field %s (this format holds timings and identities only, never text)" % _name(key))
    for key in required:
        if key not in obj:
            _reject(where, "missing field %r" % key)
    return obj


def _safe(value: Any, where: str, pattern=SAFE) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        _reject(where, "must be a short string of letters, digits, spaces and ._+-() only (no paths, markup or text)")
    return value


def _positive_int(value: Any, where: str) -> int:
    if type(value) is not int or not 0 < value <= 2 ** 53:
        _reject(where, "must be a positive integer")
    return value


def validate(data: Dict[str, Any]) -> Dict[str, Any]:
    """Return a normalized session or raise InputError with a specific, value-free reason."""
    _only(data, "session", ("format", "synthetic", "files", "blocks"))
    if data["format"] != FORMAT:
        _reject("format", "must be %s" % FORMAT)
    if type(data["synthetic"]) is not bool:
        _reject("synthetic", "must be true (invented fixture values) or false (local measurements)")
    files = data["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= 2:
        _reject("files", "must list one or two models (Model A and optionally Model B)")
    by_role: Dict[str, Dict[str, Any]] = {}
    for i, f in enumerate(files):
        where = "files[%d]" % i
        _only(f, where, ("role", "label", "sha256", "size_bytes", "status", "conditions"), ("reason",))
        if f["role"] not in ("A", "B") or f["role"] in by_role:
            _reject(where + ".role", "must be a unique A or B")
        _safe(f["label"], where + ".label", LABEL)
        if not isinstance(f["sha256"], str) or not SHA256.fullmatch(f["sha256"]):
            _reject(where + ".sha256", "must be 64 lowercase hex characters")
        _positive_int(f["size_bytes"], where + ".size_bytes")
        if f["status"] not in STATUSES:
            _reject(where + ".status", "must be measured, deferred or failed")
        if (f["status"] == "measured") == ("reason" in f):
            _reject(where + ".reason", "is required for a deferred or failed model and not allowed for a measured one")
        if "reason" in f and f["reason"] not in FILE_REASONS:
            _reject(where + ".reason", "must be one of " + ", ".join(FILE_REASONS))
        c = _only(f["conditions"], where + ".conditions", REQUIRED_CONDITIONS, OPTIONAL_CONDITIONS)
        for key in REQUIRED_CONDITIONS + OPTIONAL_CONDITIONS:
            if key == "context_tokens":
                _positive_int(c[key], where + ".conditions.context_tokens")
            elif key in c:
                _safe(c[key], "%s.conditions.%s" % (where, key))
        by_role[f["role"]] = f
    if len(by_role) == 2 and by_role["A"]["sha256"] == by_role["B"]["sha256"]:
        _reject("files", "Model A and Model B have the same sha256; compare two different models or quants")
    measured = sorted(r for r, f in by_role.items() if f["status"] == "measured")
    blocks = data["blocks"]
    if not isinstance(blocks, list) or len(blocks) > 1000:
        _reject("blocks", "must be a list of at most 1000 blocks")
    if not measured and blocks:
        _reject("blocks", "no model was measured, so there can be no timed blocks")
    normalized = []
    for i, b in enumerate(blocks):
        where = "blocks[%d]" % i
        _only(b, where, ("block", "order", "waits"))
        if type(b["block"]) is not int or b["block"] != i + 1:
            _reject(where + ".block", "blocks must be numbered 1, 2, 3 ... in execution order")
        order = b["order"]
        if not isinstance(order, list) or not all(isinstance(r, str) for r in order) or sorted(order) != measured \
                or len(set(order)) != len(order):
            _reject(where + ".order", "must list each measured model's role (A or B) exactly once, in the order it ran")
        if not isinstance(b["waits"], list):
            _reject(where + ".waits", "must be a list")
        seen = set()
        waits = []
        for j, w in enumerate(b["waits"]):
            wwhere = "%s.waits[%d]" % (where, j)
            _only(w, wwhere, ("file", "step"), ("first_visible_s", "withheld"))
            if w["file"] not in measured:
                _reject(wwhere + ".file", "must name a measured model (A or B) in this session")
            if w["step"] not in STEPS:
                _reject(wwhere + ".step", "must be one of " + ", ".join(STEPS))
            if (w["file"], w["step"]) in seen:
                _reject(wwhere, "a model has at most one wait per step in a block")
            seen.add((w["file"], w["step"]))
            if ("first_visible_s" in w) == ("withheld" in w):
                _reject(wwhere, "needs exactly one of first_visible_s or withheld")
            if "withheld" in w:
                if w["withheld"] not in WITHHELD:
                    _reject(wwhere + ".withheld", "must be one of " + ", ".join(WITHHELD))
            else:
                v = w["first_visible_s"]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                        (isinstance(v, float) and not math.isfinite(v)) or not 0 < v <= MAX_SECONDS:
                    _reject(wwhere + ".first_visible_s", "must be seconds greater than 0 and at most 3600")
            waits.append(dict(w))
        normalized.append({"block": b["block"], "order": list(b["order"]), "waits": waits})
    return {"synthetic": data["synthetic"], "files": by_role, "measured": measured, "blocks": normalized}


# --------------------------------------------------------------------------------------------------------------------
# Derivation


def _entry(block: Dict[str, Any], role: str, step: str) -> Optional[Dict[str, Any]]:
    for w in block["waits"]:
        if w["file"] == role and w["step"] == step:
            return w
    return None


def _value(block: Dict[str, Any], role: str, step: str) -> Optional[float]:
    w = _entry(block, role, step)
    return float(w["first_visible_s"]) if w is not None and "first_visible_s" in w else None


def _exact(block: Dict[str, Any], role: str, step: str) -> Fraction:
    """The recorded decimal exactly (1.2 - 1.1 is 0.1, not 0.0999...). Only called for valid waits."""
    return Fraction(repr(_value(block, role, step)))


def _round(x: Fraction) -> float:
    return float(round(x, 4))


def _stats(values: List[float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    return {"n": len(values), "median": round(statistics.median(values), 4),
            "min": round(min(values), 4), "max": round(max(values), 4)}


def _gaps(session: Dict[str, Any], keys: List[Tuple[str, str]]) -> Optional[List[Dict[str, Any]]]:
    """For (file, step) pairs that are compared with each other: None when none of them was attempted, otherwise the
    pairs lacking a valid wait in some block (withheld or no entry). An empty list means complete in every block."""
    attempted, affected = False, []
    for role, step in keys:
        withheld: Dict[str, int] = {}
        missing = 0
        for b in session["blocks"]:
            w = _entry(b, role, step)
            if w is None:
                missing += 1
            elif "withheld" in w:
                withheld[w["withheld"]] = withheld.get(w["withheld"], 0) + 1
        attempted = attempted or missing < len(session["blocks"])
        if withheld or missing:
            affected.append({"file": role, "step": step, "withheld": withheld, "missing": missing})
    return affected if attempted else None


def _per_file(session: Dict[str, Any], role: str) -> Dict[str, Any]:
    steps = {}
    for step in STEPS:
        values = [v for b in session["blocks"] if (v := _value(b, role, step)) is not None]
        withheld: Dict[str, int] = {}
        for b in session["blocks"]:
            for w in b["waits"]:
                if w["file"] == role and w["step"] == step and "withheld" in w:
                    withheld[w["withheld"]] = withheld.get(w["withheld"], 0) + 1
        steps[step] = {"stats": _stats(values), "withheld": withheld}
    reuse = None
    if _gaps(session, [(role, "follow_up_fresh")]) is not None:  # the fresh follow-up exists only for this check
        affected = _gaps(session, [(role, "follow_up"), (role, "follow_up_fresh")])
        if affected:
            reuse = {"status": "incomplete", "blocks": len(session["blocks"]), "affected": affected}
        else:
            pairs = [(_value(b, role, "follow_up"), _value(b, role, "follow_up_fresh")) for b in session["blocks"]]
            reuse = {"status": "compared", "blocks": len(pairs), "reuse_sooner": sum(r < f for r, f in pairs),
                     "reuse_median_s": round(statistics.median(r for r, _ in pairs), 4),
                     "fresh_median_s": round(statistics.median(f for _, f in pairs), 4)}
    return {"steps": steps, "reuse_vs_fresh": reuse}


def _compare_step(session: Dict[str, Any], step: str) -> Dict[str, Any]:
    blocks = session["blocks"]
    rows = [(b["order"], _value(b, "A", step), _value(b, "B", step)) for b in blocks]
    matched = [(o, a, bb) for o, a, bb in rows if a is not None and bb is not None]
    out: Dict[str, Any] = {"blocks": len(blocks), "matched_blocks": len(matched),
                           "orders": sorted({"".join(o) for o, _, _ in matched}),
                           "valid_waits": {r: sum(v is not None for v in vs)
                                           for r, vs in (("A", [a for _, a, _ in rows]), ("B", [x for _, _, x in rows]))}}
    affected = _gaps(session, [("A", step), ("B", step)])
    if affected is None:
        out["status"] = "not_measured"
        return out
    if affected:  # attempted, but a wait is withheld or absent for a file or block: never compare the remainder
        out.update(status="incomplete", affected=affected)
        return out
    diffs = [_exact(b, "A", step) - _exact(b, "B", step) for b in blocks]  # negative: A sooner
    out["a_sooner_blocks"] = sum(d < 0 for d in diffs)
    out["b_sooner_blocks"] = sum(d > 0 for d in diffs)
    if len(blocks) < MIN_BLOCKS:
        out["status"] = "too_few_blocks"
    elif len(out["orders"]) < 2:
        out["status"] = "one_order_only"
    elif all(d < 0 for d in diffs) or all(d > 0 for d in diffs):
        faster, slower = ("A", "B") if diffs[0] < 0 else ("B", "A")
        saving = statistics.median(abs(d) for d in diffs)
        slower_median = statistics.median(_exact(b, slower, step) for b in blocks)
        threshold = max(DISPLAY_MIN_S, DISPLAY_FRACTION * slower_median)
        out.update(median_difference_s=_round(saving), slower_median_s=_round(slower_median),
                   display_threshold_s=_round(threshold))
        if saving >= threshold:
            out.update(status="consistent", faster=faster)
        else:  # no directional advantage, and not evidence that the models are equally fast
            out["status"] = "below_display_threshold"
    else:
        out["status"] = "inconsistent"
    return out


def _seconds(x: float) -> str:
    return ("%.1f" if abs(x) >= 0.1 else "%.2f") % x


def _small(x: float) -> str:
    return "%.3f" % x if x >= 0.001 else "under 0.001"


def _describe(affected: List[Dict[str, Any]], blocks: int, name) -> str:
    """One sentence per model lacking valid waits, with counts.

    For example: 'Model A (x) had 1 of 4 follow-up waits withheld (timeout).'
    """
    sentences = []
    for a in affected:
        step = STEP_WAITS[a["step"]]
        count = sum(a["withheld"].values())
        if count:
            why = ", ".join(k.replace("_", " ") if len(a["withheld"]) == 1 else "%d %s" % (n, k.replace("_", " "))
                            for k, n in sorted(a["withheld"].items()))
            sentences.append("%s had %d of %d %s waits withheld (%s)." % (name(a["file"]), count, blocks, step, why))
        if a["missing"]:
            sentences.append("%s has no %s wait in %d of %d blocks." % (name(a["file"]), step, a["missing"], blocks))
    return " ".join(sentences)


def derive(session: Dict[str, Any]) -> Dict[str, Any]:
    files = session["files"]
    result: Dict[str, Any] = {
        "format": FORMAT, "synthetic": session["synthetic"], "quality": "unknown",
        "files": {role: {"label": f["label"], "sha256": f["sha256"], "size_bytes": f["size_bytes"], "status": f["status"],
                         **({"reason": f["reason"]} if "reason" in f else {}),
                         **(_per_file(session, role) if f["status"] == "measured" else {})}
                  for role, f in sorted(files.items())},
    }
    roles = sorted(files)
    measured = session["measured"]
    differences = []
    if len(roles) == 2:
        ca, cb = files["A"]["conditions"], files["B"]["conditions"]
        differences = [k for k in REQUIRED_CONDITIONS if ca[k] != cb[k]]
        result["condition_differences"] = differences
        result["disclosed_differences"] = [k for k in OPTIONAL_CONDITIONS if ca.get(k) != cb.get(k)]
    what = " and ".join(differences).replace("_", " ")

    def name(role: str) -> str:
        return "Model %s (%s)" % (role, files[role]["label"])

    if len(roles) == 1:
        role = roles[0]
        result.update(verdict="single_file",
                      statement="Only %s is in this session. There is no second model or quant to compare it with."
                      % name(role),
                      next_action="To compare models, measure Model A and Model B in one session, alternating "
                                  "their order across matched blocks.")
        if files[role]["status"] != "measured":
            result["next_action"] = _retry(files[role], name(role))
        return result
    missing = [r for r in roles if r not in measured]
    if missing:  # before the condition check: a model that did not run is never described as having run
        role = missing[0]
        has = "".join("%s has a result. " % name(r) for r in measured)
        result.update(verdict="no_comparison", statement="%s%s has no result (%s). No comparison yet." % (
            has, name(role), files[role]["reason"].replace("_", " ")), next_action=_retry(files[role], name(role), what))
        if len(missing) == 2:
            result["statement"] = "Neither model has a result. No comparison yet."
        if differences:
            result["statement"] += " The declared %s also differ%s between the models." % (
                what, "" if len(differences) > 1 else "s")
        return result
    if differences:
        result.update(verdict="not_comparable", statement="Model A and Model B ran under different conditions (%s). "
                      "Each model's waits are shown on their own." % what,
                      next_action="Match the %s before comparing models." % what)
        return result
    comparison = {step: _compare_step(session, step) for step in COMPARED}
    result["comparison"] = {step: dict(c, **({"faster_sha256": files[c["faster"]]["sha256"]} if c.get("faster") else {}))
                            for step, c in comparison.items()}
    result["display_threshold"] = {"min_s": float(DISPLAY_MIN_S), "fraction_of_slower_median": float(DISPLAY_FRACTION),
                                   "basis": "provisional display choice, not measured perception"}
    first, follow = comparison["first_question"], comparison["follow_up"]
    decided = {s: c for s, c in comparison.items() if c["status"] == "consistent"}
    small = {s: c for s, c in comparison.items() if c["status"] == "below_display_threshold"}
    undecided = {s: c for s, c in comparison.items()
                 if c["status"] not in ("consistent", "below_display_threshold", "not_measured")}
    absent = [STEP_WAITS[s] for s, c in comparison.items() if c["status"] == "not_measured"]
    if undecided:
        flagged = ", ".join("%s %s" % (STEP_NAMES[s].lower(), c["status"].replace("_", " ")) for s, c in undecided.items())
        details = "".join(" " + _describe(c["affected"], c["blocks"], name)
                          for c in undecided.values() if c["status"] == "incomplete")
        result.update(verdict="withheld", statement="Observed waits are shown. No overall speed verdict: %s.%s" % (
            flagged, details), next_action=_resolve(undecided))
    elif not decided and not small:
        result.update(verdict="withheld", statement="Neither model has matched first-question or follow-up waits.",
                      next_action="Record first-question and follow-up waits for both models in the same blocks.")
    elif not decided:
        gaps = ", ".join("%s %s s" % (STEP_NAMES[s].lower(), _small(c["median_difference_s"])) for s, c in small.items())
        result.update(verdict="below_display_threshold", statement="Too close to call: the median difference was below "
                      "the display threshold (%s).%s This does not show that Model A and Model B are equally fast." % (
                          gaps, "".join(" The %s wait was not measured." % a for a in absent)),
                      next_action="Check answer quality on your own documents before choosing. These waits did not "
                                  "separate Model A and Model B at the display threshold.")
    elif len(decided) == 2 and first["faster"] == follow["faster"]:
        result.update(verdict="sooner_for_both", statement="%s responded sooner for both questions on this machine in "
                      "these tests. Median paired savings: %s s on the first question, %s s on follow-ups." % (
                          name(first["faster"]), _seconds(first["median_difference_s"]),
                          _seconds(follow["median_difference_s"])))
    elif len(decided) == 2:
        result.update(verdict="split", statement="%s starts %s s sooner. %s responds %s s sooner on follow-ups. Which "
                      "matters more depends on how you work." % (
                          name(first["faster"]), _seconds(first["median_difference_s"]),
                          name(follow["faster"]), _seconds(follow["median_difference_s"])))
    else:
        step, c = next(iter(decided.items()))
        other = STEP_WAITS["follow_up" if step == "first_question" else "first_question"]
        if small:
            tail = "The %s difference (%s s) was below the display threshold, so that step is too close to call." % (
                other, _small(next(iter(small.values()))["median_difference_s"]))
        else:
            tail = "The %s wait was not measured." % other
        result.update(verdict="one_step_only", statement="%s responded sooner on the %s in these tests. %s" % (
            name(c["faster"]), STEP_NAMES[step].lower(), tail))
    result.setdefault("next_action", "Check answer quality on your own documents before choosing. A faster reply "
                                     "says nothing about which model or quant answers better.")
    return result


def _retry(f: Dict[str, Any], name: str, match: str = "") -> str:
    matched = ", with the %s matched between the models" % match if match else ""
    if f.get("reason") == "memory_pressure":
        return "Retry %s after memory pressure subsides%s." % (name, matched)
    return "Rerun %s%s; it did not complete (%s)." % (name, matched, f.get("reason", "other").replace("_", " "))


def _resolve(undecided: Dict[str, Dict[str, Any]]) -> str:
    step, c = next(iter(undecided.items()))
    label = STEP_NAMES[step].lower()
    if c["status"] == "incomplete":
        return "Repeat the session with both models; comparing the %s needs a valid wait from each model in " \
               "every block." % label
    if c["status"] == "too_few_blocks":
        more = MIN_BLOCKS - c["matched_blocks"]
        return "Run %d more matched block%s with both models for the %s." % (more, "" if more == 1 else "s", label)
    if c["status"] == "one_order_only":
        return "Run a matched block with the models in the opposite order for the %s." % label
    return "Repeat matched blocks, alternating which model runs first, to resolve the %s direction." % label


# --------------------------------------------------------------------------------------------------------------------
# Rendering


def _cell(entry: Optional[Dict[str, Any]]) -> str:
    stats = (entry or {}).get("stats")
    withheld = sum((entry or {}).get("withheld", {}).values())
    if not stats:
        return "withheld %d" % withheld if withheld else "-"
    text = "%.2f (%.2f-%.2f)" % (stats["median"], stats["min"], stats["max"])
    return text + (" +%d withheld" % withheld if withheld else "")


def _size(n: int) -> str:
    return "%.2f GiB" % (n / 2 ** 30) if n >= 2 ** 30 else "%.0f MiB" % (n / 2 ** 20)


def _table(result: Dict[str, Any], measured: List[str]) -> List[str]:
    """Columns sized to their widest cell with three spaces between them, so withheld counts never run together."""
    rows = []
    for step in ("first_question", "follow_up", "follow_up_fresh", "load"):
        cells = [_cell(result["files"][r]["steps"][step]) for r in measured]
        if step == "first_question" and all(cell == "-" for cell in cells):
            rows.append((STEP_NAMES[step], ["Not measured"]))
        elif any(cell != "-" for cell in cells):
            rows.append((STEP_NAMES[step], cells))
    heads = ["Model " + r for r in measured]
    widths = [max([len(h)] + [len(cells[i]) for _, cells in rows if len(cells) == len(heads)])
              for i, h in enumerate(heads)]
    return [("  %-17s" % label + "   ".join(c.ljust(w) for c, w in zip(cells, widths))).rstrip()
            for label, cells in [("", heads)] + rows]


def render(result: Dict[str, Any], session: Dict[str, Any]) -> str:
    lines = ["Document chat waits on one machine (experimental, offline)"]
    if result["synthetic"]:
        lines.append("SYNTHETIC FIXTURE: invented values, not a measurement.")
    lines.append(PROVENANCE)
    lines.append("")
    for role, f in result["files"].items():
        state = f["status"] + (" (%s)" % f["reason"].replace("_", " ") if "reason" in f else "")
        lines.append("Model %s  %s · sha256 %s… · %s · %s" % (role, f["label"], f["sha256"][:12], _size(f["size_bytes"]), state))
    conditions = [session["files"][r]["conditions"] for r in sorted(session["files"])]
    if len(conditions) == 1 or not result.get("condition_differences"):
        c = conditions[0]
        lines.append("Conditions  %s · %s · %s · context %d tokens · workload %s · generation %s" % (
            c["machine"], c["runtime"], c["backend"], c["context_tokens"], c["workload"], c["generation"]))
    else:
        for key in result["condition_differences"]:
            lines.append("Differs     %s: Model A %s, Model B %s" % (key.replace("_", " "), conditions[0][key], conditions[1][key]))
    for key in result.get("disclosed_differences", []):
        lines.append("Note        %s differs between the models (disclosed, not matched)." % key)
    measured = [r for r, f in result["files"].items() if f["status"] == "measured"]
    if measured:
        lines.append("")
        lines.append("Seconds to first visible text, median (min-max) over valid blocks:")
        lines.extend(_table(result, measured))
        for r in measured:
            reuse = result["files"][r].get("reuse_vs_fresh")
            if reuse and reuse["status"] == "compared":
                lines.append("  Model %s reusing the unchanged document: follow-up %.2f s vs %.2f s fresh (reuse sooner in %d of %d blocks)."
                             % (r, reuse["reuse_median_s"], reuse["fresh_median_s"],
                                reuse["reuse_sooner"], reuse["blocks"]))
            elif reuse:
                lines.append("  Model %s reuse vs fresh follow-up: not compared. %s" % (
                    r, _describe(reuse["affected"], reuse["blocks"], lambda role: "Model " + role)))
    lines.append("")
    lines.append("Result: " + result["statement"])
    for step, c in (result.get("comparison") or {}).items():
        if c["status"] == "not_measured":
            continue
        if c["status"] == "incomplete":
            lines.append("  %s: not compared. Valid waits: Model A %d, Model B %d of %d blocks." % (
                STEP_NAMES[step], c["valid_waits"]["A"], c["valid_waits"]["B"], c["blocks"]))
            continue
        if c["status"] == "below_display_threshold":  # no per-block tally: it would read as a direction
            lines.append("  %s: median difference %s s over %d matched blocks (orders %s), below the %s s display "
                         "threshold. No direction shown." % (STEP_NAMES[step], _small(c["median_difference_s"]),
                                                             c["matched_blocks"], ", ".join(c["orders"]),
                                                             _small(c["display_threshold_s"])))
            continue
        line = "  %s: Model A sooner in %d, Model B sooner in %d of %d matched blocks (orders %s)" % (
            STEP_NAMES[step], c["a_sooner_blocks"], c["b_sooner_blocks"], c["matched_blocks"], ", ".join(c["orders"]))
        if c["status"] == "consistent":
            line += ", median saving %s s" % _seconds(c["median_difference_s"])
        lines.append(line + ".")
    if result.get("comparison"):
        lines.extend(DISPLAY_RULE)
    lines.append(QUALITY)
    lines.append("Next: " + result["next_action"])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m infergrade.file_choice",
                                     description="[experimental] Compare models for document chat: the waits for "
                                                 "Model A and optionally Model B, each an exact model or quant "
                                                 "identified by sha256, from one local session file. Offline; "
                                                 "nothing is measured or uploaded.")
    parser.add_argument("session", help="session JSON file (format %s)" % FORMAT)
    parser.add_argument("--json", action="store_true", help="print the derived result as JSON")
    args = parser.parse_args(argv)
    try:
        with open(args.session, "rb") as handle:
            raw = handle.read(MAX_BYTES + 1)
    except OSError as exc:
        print("Cannot read the session file (%s)." % exc.__class__.__name__, file=sys.stderr)
        return 2
    try:
        session = validate(load(raw))
    except InputError as exc:
        print("Invalid session file: %s. Nothing was compared." % exc, file=sys.stderr)
        return 2
    result = derive(session)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) if args.json else render(result, session))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
