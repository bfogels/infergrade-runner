#!/usr/bin/env python3
"""What another setup of the same model loses against a reference setup, on the same questions (experimental).

  python3 scripts/setup_effects.py report --reference runs/q8 --variant runs/q4 --variant runs/q2 --divergence div/q4.json div/q2.json --output effects
  python3 scripts/setup_effects.py run --reference Model-Q8_0.gguf --variant Model-Q4_K_M.gguf --kv-cache q8_0 --output effects/model

A setup is a model file and how it is served: another quantization, or the same file with a lower-precision KV cache.
`report` reads finished runs of the public benchmark lane and asks no model. `run` asks the reference and every
variant the same panels with thinking off and greedy decoding, then writes the same report. The same command again
continues a stopped run.

Nothing here writes a prompt, reads a reply or grades. Which runs may be compared, the interval of a difference and
every statement about it are the lane's own (public_harness_compare, paired_difference, exact_margin, unit_margin).
This command pairs the runs by panel, adds up the questions and says the result in words.
See docs/comparing-setups.md.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/runner-core/src")]
import capability_index as index  # noqa: E402 - the helpers that fetch the pinned server and ask one panel
import setup_effects_html  # noqa: E402
from infergrade import exact_margin as exact  # noqa: E402
from infergrade import gguf  # noqa: E402
from infergrade import index_components as rules  # noqa: E402
from infergrade import paired_analysis  # noqa: E402
from infergrade import paired_difference as paired  # noqa: E402
from infergrade import public_harness as lane  # noqa: E402
from infergrade import public_harness_compare as pair  # noqa: E402
from infergrade import public_harness_kv_cache as kv_cache  # noqa: E402
from infergrade import quant_divergence as divergence  # noqa: E402
from infergrade import quant_identity  # noqa: E402
from infergrade import unit_margin  # noqa: E402
from infergrade.atomic_json import write_json_atomic  # noqa: E402
from infergrade.process_locks import file_lock  # noqa: E402

VERSION = "infergrade.setup_effects.experimental_1"
PROTOCOL = "paired_v1"  # thinking off, greedy: the lane's mode for comparing setups of one model
PANELS = ("mmlu-pro-compare-200-v1", "bfcl-single-turn-120-v1", "ifbench-100-v1")
REPLY_LIMIT = 2048  # with thinking off a reply is an answer alone
RESOLVE = (0.01, 0.02, 0.05)  # the losses, as fractions, for which the report says how many questions would settle them
WAYS = ("as_graded", "cut_off_counted_as_lost", "cut_off_counted_as_won")
DEFAULT_CACHE = "f16"  # what llama-server uses when a request names no KV cache types
POOLED = "Pooled question by question: every question counts once, so a larger benchmark weighs more. Not the capability index's weighting."
SCOPE = "Not a capability score. A result holds for this model, these questions and this mode. The reference is a yardstick, not the truth."
NOT_QUALITY = "It says how far the file's choice of the next token moved on a text, not how good its answers are."


class EffectsError(RuntimeError):
    """The message is for the person at the terminal."""


# The rules ---------------------------------------------------------------------------------------------

def draft_rules() -> Dict[str, float]:
    """The loss that the draft index rules accept between two setups of one model, their error rate, and the share of
    cut-off replies above which they ask for a second run with more room."""
    spec = rules.load_spec()
    return {"margin": rules.rule(spec, "margins", "same_checkpoint"), "alpha": rules.rule(spec, "error_control", "alpha"),
            "cut_off_share": rules.rule(spec, "response_budget", "cut_off_share")}


@lru_cache(maxsize=None)
def component_of(benchmark: str) -> Optional[str]:
    """The index component that asks this benchmark. Its settings and its counted metric are reused."""
    for name, spec in index.COMPONENTS.items():
        if spec.get("agent"):
            continue
        panels = [tier[name] for tier in index.TIERS.values() if name in tier] + ([index.ON_REQUEST[name]] if name in index.ON_REQUEST else [])
        if any(lane.load_panel(panel)["benchmark"] == benchmark for panel in panels):
            return name
    return None


def index_role(benchmark: str) -> Optional[str]:
    """What the capability index does with this benchmark: "counted", or "diagnostic" (shown, never part of the number). None: it is not in the index."""
    component = component_of(benchmark)
    return None if not component else "diagnostic" if index.COMPONENTS[component].get("diagnostic") else "counted"


def pooled_on(rows: Sequence[Mapping[str, Any]]) -> str:
    """What a variant's result rests on, by name: one benchmark, or the ones that were pooled."""
    names = [row["name"] for row in rows]
    return names[0] if len(names) == 1 else "%s and %s, pooled" % (", ".join(names[:-1]), names[-1])


def named(benchmark: str) -> Tuple[str, str]:
    """(what the benchmark is called, the grade that counts): the index's where it has the benchmark, else the lane's first."""
    component = component_of(benchmark)
    return (index.COMPONENTS[component]["name"], index.COMPONENTS[component]["metric"]) if component else (benchmark, lane.METRICS[benchmark][0])


# Is it the same model? ------------------------------------------------------------------------------------

def model_named(label: str) -> Tuple[str, Optional[str]]:
    """(the model a label names, its quantization). The quantization is the one quant_identity finds in the label; the
    model is what is left of the label without it."""
    words = [word for word in re.split(r"[\s.\-_]+", label.strip().lower()) if word]
    found = quant_identity.infer_quantization_from_label(label)
    if found["status"] == "unknown" or not found["canonical"]:
        return "_".join(words), None
    for size in (4, 3, 2, 1):  # the longest run of words that is this quantization
        for start in range(len(words) - size + 1):
            if quant_identity.canonicalize_quantization_scheme("_".join(words[start:start + size]))["canonical"] == found["canonical"]:
                return "_".join(words[:start] + words[start + size:]), found["canonical"]
    return "_".join(words), None


def other_model(reference: Mapping[str, Any], variant: Mapping[str, Any]) -> Optional[str]:
    """Why a variant cannot be taken for another setup of the reference's model. One file is one model. Two files are
    taken for one model only if both labels name a quantization and are equal without it."""
    if reference.get("sha256") and reference["sha256"] == variant.get("sha256"):
        return None
    (one, first), (two, second) = model_named(reference["label"]), model_named(variant["label"])
    for label, quant in ((reference["label"], first), (variant["label"], second)):
        if quant is None:
            return ("nothing shows that it is the same model: the label %s names no quantization that Runner knows, such as q8_0 or fp16, "
                    "so it cannot be told apart from the model's name" % label)
    if one != two:
        return "it is not the same model: its label names %s, and the reference's names %s" % (two or "no model", one or "no model")
    return None


def other_file(reference: Path, variant: Path) -> Optional[str]:
    """The same question for two GGUF files, by what the files declare. Whatever a file does not say decides nothing."""
    shapes = [gguf.read_gguf_architecture(str(path)) for path in (reference, variant)]
    if None not in shapes and shapes[0] != shapes[1]:
        return "it is not the same model: its file is a %s model, and the reference's a %s model" % (shapes[1], shapes[0])
    tokens = [divergence.read_gguf_vocabulary_size(str(path)) for path in (reference, variant)]
    if None not in tokens and tokens[0] != tokens[1]:
        return "it is not the same model: its file declares %d tokens, and the reference's %d" % (tokens[1], tokens[0])
    return None


# Reading the runs ---------------------------------------------------------------------------------------

def _is_run(folder: Path) -> bool:
    return (folder / "report.json").is_file() or (folder / "run.json").is_file()


def run_folders(paths: Sequence[Any]) -> List[Path]:
    """Each path is one run folder of the lane, or a folder that holds them."""
    found: List[Path] = []
    for name in paths:
        path = Path(name).expanduser().resolve()
        if not path.is_dir():
            raise EffectsError("there is no folder %s" % path)
        inside = [path] if _is_run(path) else sorted(child for child in path.iterdir() if child.is_dir() and _is_run(child))
        if not inside:
            raise EffectsError("%s holds no run of the public benchmark lane" % path)
        found += inside
    return found


def read_setup(paths: Sequence[Any], what: str) -> Dict[str, Any]:
    """The runs of one setup, by panel. Nothing is verified here: the lane's comparison does that for every pair."""
    runs: Dict[str, Dict[str, Any]] = {}
    seen: Dict[str, Dict[str, Any]] = {}
    for folder in run_folders(paths):
        try:
            record = json.loads((folder / ("report.json" if (folder / "report.json").is_file() else "run.json")).read_text(encoding="utf-8"))
            identity = record["identity"]
            panel, model, cache = identity["panel_id"], identity["model"], identity["server"].get(kv_cache.FIELD)
            about = {"label": model["label"], "sha256": model.get("sha256"), kv_cache.FIELD: cache}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            raise EffectsError("%s holds no readable run of the public benchmark lane" % folder) from None
        if panel in runs:
            raise EffectsError("%s has two runs of %s (%s and %s). Give one" % (what, panel, runs[panel]["folder"].name, folder.name))
        runs[panel] = {"folder": folder, "state": record.get("state"), "unfinished": unfinished(record)}
        seen[json.dumps(about, sort_keys=True)] = about
    if len(seen) > 1:
        raise EffectsError("%s holds runs of more than one setup (%s). Give the runs of one setup" % (
            what, ", ".join(sorted({"%s%s" % (about["label"], cache_words(about[kv_cache.FIELD], " with ")) for about in seen.values()}))))
    return {**next(iter(seen.values())), "runs": runs}


def unfinished(record: Mapping[str, Any]) -> str:
    """Why a run that is not complete has no score to compare, in the lane's own words where it has any."""
    summary = record.get("summary") or {}
    told = (record.get("no_score") or {}).get("words")
    if told:
        return "has no score: %s" % told
    without = (summary.get("ungraded") or 0) + (summary.get("missing") or 0)
    if without and ((record.get("attempts") or [{}])[-1]).get("outcome") == "finished":  # a report from before the lane named this ending
        return "has no score: everything was asked, and %d of %s items have no grade" % (without, summary.get("scheduled"))
    return "is not finished (%s of %s answered)" % (summary.get("graded"), summary.get("scheduled"))


def cache_words(cache: Optional[Mapping[str, str]], before: str = "") -> str:
    return "" if not cache else "%sa %s K and a %s V cache" % (before, cache["k"], cache["v"])


# One benchmark, then all of them ---------------------------------------------------------------------------

def judged(gains: int, losses: int, questions: int, margin: float, alpha: float) -> Dict[str, Any]:
    """The lane's answer for right-or-wrong questions, with the statements it makes about it."""
    answer = paired.compare(gains, losses, questions, margin, alpha)
    answer["outcome"], answer["larger_than_margin"] = pair.outcome(answer)
    return answer


def exact_check(answer: Mapping[str, Any], margin: float, alpha: float) -> Dict[str, Any]:
    """Whether the exact p-value also carries what the interval says. It can only take a statement back.

    The interval rests on an approximation, and with few changed answers it is wrong more often than it says. So a loss or a gain
    counts only if the exact p-value of "the difference is below zero", or above, is at most alpha / 2 as well, and a statement
    about the tolerated loss only if exact_margin's checked verdict keeps it.
    """
    gains, losses, questions = answer["gains"], answer["losses"], answer["items"]
    checked = exact.checked_verdict(gains, losses, questions, margin, alpha)
    found: Dict[str, Any] = {"needed": alpha / 2, "change": None, "change_p_value": None, "verdict": checked["verdict"],
                             "verdict_p_value": checked["p_values"].get(checked["without_check"]), "taken_back": []}
    if answer["change_detected"]:
        test = exact.p_below if answer["change_detected"] == "loss" else exact.p_above
        found["change_p_value"] = test(gains, losses, questions, 0.0)
        if found["change_p_value"] <= alpha / 2:
            found["change"] = answer["change_detected"]
        else:
            found["taken_back"].append("a %s (p = %.3f, and %.3f is needed)" % (answer["change_detected"], found["change_p_value"], alpha / 2))
    if checked["verdict"] != checked["without_check"]:
        found["taken_back"].append("%s (p = %.3f, and %.3f is needed)" % (
            "that any loss is smaller than the tolerated one" if checked["without_check"] == "no_damage_beyond_margin" else "that the loss is larger than the tolerated one",
            found["verdict_p_value"], alpha / 2))
    return found


SHORT = {"loss": "loses %.1f points", "no_loss_shown": "no loss shown", "not_enough": "not enough questions to tell", "withheld": "no result",
         "depends_on_reply_limit": "depends on the reply limit"}


def in_words(answer: Mapping[str, Any], margin: float, depends: Sequence[str] = (), weak: Sequence[str] = (),
             check: Optional[Mapping[str, Any]] = None, on: Optional[str] = None) -> Tuple[str, str]:
    """(the kind of result, the result in plain words), from the lane's own statements about an interval.

    `on` names what the questions are, for a result that stands for a whole variant: "loses 16.7 points on BFCL single-turn (120 questions)".
    A number without its benchmark reads as a loss of the model on everything.

    `change_detected` says whether the whole interval is on one side of zero, and `verdict` on which side of the tolerated loss it lies.
    A statement that depends on how cut-off replies are counted is none, and neither is one that the exact check takes back.
    """
    if answer["verdict"] == "withheld":
        return "withheld", "no result: %s" % "; ".join(weak or ["a run is too weak to carry one"])
    if depends:
        return "depends_on_reply_limit", ("depends on the reply limit: counted as graded, with every cut-off reply counted as lost, and with every one "
                                          "counted as won, the answer is not the same")
    if answer["interval"] is None:
        return "not_enough", "not enough questions to tell: %s, so there is no interval" % (answer.get("withheld_because") or "too few answers changed")
    points, over = 100 * margin, ("on %s (%s questions)" % (on, format(answer["items"], ",")) if on else "over %s questions" % format(answer["items"], ","))
    change, verdict = (check["change"], check["verdict"]) if check else (answer["change_detected"], answer["verdict"])
    difference, (low, high) = 100 * answer["difference"], (100 * end for end in answer["interval"])
    if change == "loss":
        size = ("That is more than the tolerated %g points" if verdict == "damage_beyond_margin" else "That is less than the tolerated %g points"
                if verdict == "no_damage_beyond_margin" else "Whether that is more than the tolerated %g points is open") % points
        return "loss", "loses %.1f points (%.1f to %.1f) %s. %s" % (-difference, -high, -low, over, size)
    if change == "gain":
        return "no_loss_shown", "no loss shown: %s it scores %.1f points higher (%.1f to %.1f). An improvement is not a claim until new questions confirm it" % (over, difference, low, high)
    shown = "%s the difference is %+.1f points (%+.1f to %+.1f)" % (over, difference, low, high)
    if verdict == "no_damage_beyond_margin":
        return "no_loss_shown", "no loss shown: %s, so any loss is smaller than the tolerated %g points" % (shown, points)
    return "not_enough", "not enough questions to tell: %s, which leaves a loss of up to %.1f points open" % (shown, max(0.0, -low))


def each_way(found: Mapping[str, Any], margin: float, questions: int) -> str:
    """What each of the lane's three ways of counting cut-off replies says, in the short words of a result."""
    told = []
    for way, before in zip(WAYS, ("as graded", "counted as lost", "counted as won")):
        kind, _words = in_words({**found[way], "items": questions}, margin)
        told.append("%s, %s" % (before, SHORT[kind] % -(100 * found[way]["difference"]) if kind == "loss" else SHORT[kind]))
    return "; ".join(told)


def said(answer: Mapping[str, Any], margin: float, alpha: float, depends: Sequence[str] = (), weak: Sequence[str] = (), on: Optional[str] = None) -> Dict[str, Any]:
    """The result of one benchmark or of the pool: its kind, its words, and what the exact check took back. `on`: see `in_words`."""
    check = exact_check(answer, margin, alpha) if "gains" in answer and answer["verdict"] != "withheld" and not depends else None
    kind, words = in_words(answer, margin, depends, weak, check, on)
    if check and check["taken_back"]:
        words += ". The interval alone would also say %s; the exact check does not confirm it" % " and ".join(check["taken_back"])
    short = SHORT[kind] % -(100 * answer["difference"]) if kind == "loss" else SHORT[kind]
    return {"kind": kind, "short": short, "words": words, "exact_check": check}


def one_benchmark(reference: Path, variant: Path, margin: float, alpha: float) -> Tuple[Dict[str, Any], Optional[Dict[str, List[int]]]]:
    """One panel that both setups ran: the lane's comparison, and for right-or-wrong questions the change of every question."""
    try:
        if reference == variant:
            raise lane.HarnessError("a run cannot be compared with itself")
        (before, first), (after, second) = pair.load_as_found(reference, vllm=True), pair.load_as_found(variant, vllm=True)
        found = pair.compare([before], [after], margin, alpha, cache_types=True, vllm=True, with_caveats=True)  # the rules of `public-benchmark compare`
        pair.with_regrade_caveats(found, {"comparator": [(before, first)], "candidate": [(after, second)]})
    except lane.HarnessError as error:
        return {"state": "refused", "reason": str(error).replace("these runs cannot be compared: ", "")}, None
    except (KeyError, TypeError, AttributeError, IndexError, ValueError):
        return {"state": "refused", "reason": "a report is not one that the public benchmark lane wrote"}, None
    benchmark = lane.load_panel(found["panel_id"])["benchmark"]
    name, metric = named(benchmark)
    answer = found["metrics"][metric]
    sides = {"comparator": "reference", "candidate": "variant"}
    weak = ["the %s: %s" % (sides[side], spot) for side, spots in found["weak_spots"].items() for spot in spots]
    # Beside a result that stands: many replies cut off or empty, thinking that was not as asked, a regrade that is missing or could not run.
    caveats = [{"side": sides[side], **caveat} for side, told in found["caveats"].items() for caveat in told]
    much = [one for one in caveats if one["caveat"] == pair.CUT_OFF]
    if answer["verdict"] == "withheld" and answer["budget_specific"]:  # so many replies were cut off that they decide, and the three ways do not agree
        weak += ["the %s: %s" % (one["side"], one["words"]) for one in much]
        weak.append("the answer changes with how they are counted: %s" % each_way(answer["cut_off_check"], margin, found["items"]))
    depends = ["the reply limit"] if answer["budget_specific"] and answer["verdict"] != "withheld" else []  # the lane's own three ways of counting cut-off replies
    binary = answer.get("answers") is not None
    row: Dict[str, Any] = {
        "state": "withheld" if answer["verdict"] == "withheld" else "compared", "panel": found["panel_id"], "benchmark": benchmark, "name": name, "metric": metric,
        "protocol": found["protocol"], "reply_limit": found.get("output_tokens_per_item_limit") or found.get("output_tokens_per_reply_limit"),
        "questions": found["items"], "diagnostic": benchmark in lane.DIAGNOSTIC, "index_role": index_role(benchmark),
        "score": {side: (answer["passed"][key] / found["items"] if binary else answer["mean"][key]) for side, key in (("reference", "comparator"), ("variant", "candidate"))},
        "difference_points": 100 * answer["difference"], "interval_points": [100 * end for end in answer["interval"]] if answer["interval"] else None,
        "counts": {"both_right": answer["answers"]["both_right"], "both_wrong": answer["answers"]["both_wrong"],
                   "only_reference_right": answer["answers"]["lost"], "only_variant_right": answer["answers"]["gained"]} if binary else None,
        "cut_off": {side: found["observed"][key]["cut_off"] for side, key in (("reference", "comparator"), ("variant", "candidate"))},
        "cut_off_in_either": answer["cut_off_check"]["cut_off_in_either"], "depends_on_reply_limit": bool(depends), "weak_spots": weak, "caveats": caveats,
        # What each of the three ways of counting cut-off replies gives, in points. They agree wherever a result stands beside many of them.
        "cut_off_check": {way: {"difference_points": 100 * answer["cut_off_check"][way]["difference"],
                                "interval_points": [100 * end for end in answer["cut_off_check"][way]["interval"]] if answer["cut_off_check"][way]["interval"] else None,
                                "verdict": answer["cut_off_check"][way]["verdict"], "change_detected": answer["cut_off_check"][way]["change_detected"]} for way in WAYS},
        "result": said(answer, margin, alpha, depends, weak),
        "lane": {"compare_version": found["compare_version"], "verdict": answer["verdict"], "outcome": answer["outcome"], "change_detected": answer["change_detected"],
                 "budget_label": answer["budget_label"], "identity_sha256": found["identity_sha256"]}}
    row["beside_the_result"] = caveat_lines(row)  # the caveats in words, for the text report and the page
    # Pooled: single replies graded right or wrong, with a verdict, and not a benchmark that nothing may combine with others.
    if not binary or "gains" not in answer or row["state"] != "compared" or row["diagnostic"] or benchmark in lane.MANY_REPLIES or benchmark == lane.documents.BENCHMARK:
        return row, None
    ways = {way: [int(change) for (change,) in pair.changes(before["items"], after["items"], metric, counts).values()]
            for way, counts in zip(WAYS, (None, -1, 1))}
    if (ways["as_graded"].count(1), ways["as_graded"].count(-1)) != (answer["gains"], answer["losses"]):
        row["not_pooled"] = "the changes counted here are not the ones the lane's comparison counted"
        return row, None
    return row, ways


def other_methods(changes: Sequence[int], tango: Sequence[float]) -> Dict[str, Any]:
    """The same paired answers through the two other paired tools of this repository, so that another answer is seen and not chosen away.

    The lane and the draft index rules use Tango's score interval (paired_difference). paired_analysis takes the wider of a bootstrap and
    an adjusted Wald interval, and `capability_index.py compare` a normal approximation. All three are 95% intervals in points.
    """
    def says(low: float, high: float) -> Optional[str]:
        return "loss" if high < 0 else "gain" if low > 0 else None

    wide = paired_analysis.combined_interval(list(changes))["interval_points"]
    mean, error = index.mean_and_error({str(number): (float(change), 1) for number, change in enumerate(changes)})
    if error is not None and error <= 1e-12:  # as capability_index.difference does when no question differed from the rest
        error = index.wilson(0, len(changes))[1] / 1.959964
    normal = None if error is None else [100 * (mean - 1.96 * error), 100 * (mean + 1.96 * error)]
    found = {"paired_difference": {"interval_points": [100 * end for end in tango], "says": says(*tango)},
             "paired_analysis": {"interval_points": wide, "says": says(*wide)},
             "capability_index_compare": {"interval_points": normal, "says": says(*normal) if normal else None}}
    return {**found, "agree": len({one["says"] for one in found.values()}) == 1}


def questions_needed(changed: int, questions: int, alpha: float) -> Dict[str, Any]:
    """How many paired questions it takes to tell a loss of 1, 2 and 5 points from none, at the share of answers that differed here.

    Two existing plans, which answer for two kinds of questions: paired_difference.items_to_clear for questions drawn at random from a
    large pool, and unit_margin.questions_needed for a fixed set. Both aim at four chances in five and both are estimates.
    """
    rate = paired.plausible_flip_rate(changed, questions)
    return {"answers_that_differ": changed, "share": changed / questions, "share_assumed": rate,
            "drawn_at_random": {"%g" % (100 * loss): paired.items_to_clear(rate, loss, 0.0, alpha) for loss in RESOLVE},
            "fixed_set": {"%g" % (100 * loss): unit_margin.questions_needed(loss, rate, level=alpha / 2) for loss in RESOLVE}}


def pooled(rows: Sequence[Mapping[str, Any]], ways: Sequence[Mapping[str, List[int]]], margin: float, alpha: float) -> Optional[Dict[str, Any]]:
    """All questions of the benchmarks that could be pooled, each counted once."""
    if not rows:
        return None
    changes = {way: [change for one in ways for change in one[way]] for way in WAYS}
    answers = {way: judged(values.count(1), values.count(-1), len(values), margin, alpha) for way, values in changes.items()}
    answer = answers["as_graded"]
    depends = [name for name in pair._STATEMENTS if len({str(way[name]) for way in answers.values()}) > 1]  # the lane's rule for one benchmark, on the pool
    right = {side: sum(round(row["score"][side] * row["questions"]) for row in rows) for side in ("reference", "variant")}
    result = said(answer, margin, alpha, depends, on=pooled_on(rows))
    shown_only = [row["name"] for row in rows if row.get("index_role") == "diagnostic"]
    if shown_only:  # a loss on a benchmark that the index never counts is no loss of the index
        result["words"] += ". The capability index shows %s as a diagnostic and never counts it" % " and ".join(shown_only)
    return {"benchmarks": [row["name"] for row in rows], "panels": [row["panel"] for row in rows], "questions": answer["items"],
            "score": {side: right[side] / answer["items"] for side in right},
            "difference_points": 100 * answer["difference"], "interval_points": [100 * end for end in answer["interval"]],
            "counts": {key: sum(row["counts"][key] for row in rows) for key in ("both_right", "both_wrong", "only_reference_right", "only_variant_right")},
            "cut_off_in_either": sum(row["cut_off_in_either"] for row in rows), "depends_on_reply_limit": bool(depends),
            "cut_off_check": {way: {"difference_points": 100 * one["difference"], "interval_points": [100 * end for end in one["interval"]]} for way, one in answers.items()},
            "result": result, "lane": {name: answer[name] for name in pair._STATEMENTS},
            "more_questions": questions_needed(answer["gains"] + answer["losses"], answer["items"], alpha),
            "other_methods": other_methods(changes["as_graded"], answer["interval"]), "_changes": changes["as_graded"]}


def one_variant(reference: Mapping[str, Any], variant: Mapping[str, Any], margin: float, alpha: float, cut_off_share: float) -> Dict[str, Any]:
    same_file = bool(reference["sha256"]) and reference["sha256"] == variant["sha256"]
    found: Dict[str, Any] = {"label": variant["label"], "sha256": variant["sha256"], kv_cache.FIELD: variant[kv_cache.FIELD],
                             "differs_in": kv_cache.FIELD if same_file else "model_file", "refused": other_model(reference, variant),
                             "benchmarks": [], "not_compared": [], "pooled": None, "token_level": [], "notes": []}
    if found["refused"]:
        found["result"] = {"kind": "refused", "short": "not compared", "words": "not compared: " + found["refused"]}
        return found
    kept: List[Tuple[Dict[str, Any], Dict[str, List[int]]]] = []
    for panel in sorted({*reference["runs"], *variant["runs"]}, key=lambda name: (PANELS.index(name) if name in PANELS else len(PANELS), name)):
        sides = reference["runs"].get(panel), variant["runs"].get(panel)
        if None in sides:
            found["not_compared"].append({"panel": panel, "reason": "only the %s ran it" % ("reference" if sides[1] is None else "variant")})
            continue
        row, ways = one_benchmark(sides[0]["folder"], sides[1]["folder"], margin, alpha)
        if row["state"] == "refused":
            without = ["the %s's run %s" % (side, run["unfinished"]) for side, run in zip(("reference", "variant"), sides) if run["state"] != "complete"]
            found["not_compared"].append({"panel": panel, "reason": "; ".join(without) or row["reason"]})
            continue
        found["benchmarks"].append(row)
        if ways is not None:
            kept.append((row, ways))
        for side, cut in row["cut_off"].items():  # the draft rules are stricter here than the comparison
            if cut_off_share * row["questions"] < cut:
                found["notes"].append("%s: %d of %d replies of the %s were cut off. Above %g%% the draft index rules ask for a second run with twice the reply limit." % (
                    row["name"], cut, row["questions"], side, 100 * cut_off_share))
        if row["protocol"] != PROTOCOL:
            found["notes"].append("%s was not asked with thinking off and greedy decoding (%s), so part of what differs is the luck of the draw." % (row["name"], row["protocol"]))
    found["pooled"] = pooled([row for row, _ in kept], [ways for _, ways in kept], margin, alpha)
    left = [row["name"] for row in found["benchmarks"] if row not in [one for one, _ in kept]]
    if found["pooled"]:
        found["result"] = found["pooled"]["result"]
        if left:
            found["notes"].append("Not pooled: %s. Only right-or-wrong single replies with a result of their own are." % ", ".join(left))
        others = found["pooled"]["other_methods"]
        if not others["agree"]:
            found["notes"].append("The paired tools of this repository do not agree here. Tango's score interval, which the comparison and the draft rules use, is %s. "
                                  "paired_analysis gives %s, and `capability_index.py compare` %s." % tuple(
                                      "%+.1f to %+.1f (%s)" % (*one["interval_points"], one["says"] or "no loss or gain") for one in (
                                          others["paired_difference"], others["paired_analysis"], others["capability_index_compare"])))
    elif found["benchmarks"]:
        weak = sorted({spot for row in found["benchmarks"] for spot in row["weak_spots"]})
        found["result"] = {"kind": "withheld" if weak else "not_pooled", "short": "no result",
                           "words": "no result: %s" % "; ".join(weak) if weak else "no pooled result: no benchmark here has single replies graded right or wrong"}
    else:
        found["result"] = {"kind": "refused", "short": "not compared", "words": "not compared: %s" % (
            "; ".join("%s, %s" % (one["panel"], one["reason"]) for one in found["not_compared"]) or "the two setups have no panel in common")}
    return found


# The token-level measure ----------------------------------------------------------------------------------

def token_level(files: Sequence[Any], reference: Mapping[str, Any], variants: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Add what `quant_divergence compare` measured to each variant whose file it is. Returns the records that were not used, with the reason."""
    unused, good = [], []
    for name in files:
        try:
            record = divergence.validate_record(divergence._load_json(str(name), "record"))
        except divergence.DivergenceError as error:
            unused.append({"file": str(name), "reason": str(error)})
            continue
        if record["reference"]["sha256"] != reference["sha256"]:
            unused.append({"file": str(name), "reason": "it was measured against another reference file"})
        else:
            good.append(record)
    try:
        groups = divergence.group_records(good)
    except divergence.DivergenceError as error:
        return unused + [{"file": "all records", "reason": str(error)}]
    for group in groups:
        floor = next((row["statistics"] for row in group["rows"] if row["role"] == "self_control"), None)
        for row in group["rows"]:
            mine = [variant for variant in variants if variant["sha256"] == row["candidate"]["sha256"] and variant["differs_in"] == "model_file"]
            if row["role"] == "candidate" and not mine:
                unused.append({"file": "the record of %s" % row["candidate"]["label"], "reason": "no variant of this report is that file"})
            for variant in mine:
                if row["role"] == "candidate":
                    variant["token_level"].append({
                        "reference_key": group["reference_key"], "text_sha256": group["corpus"]["sha256"], "tokens": group["scored_tokens"],
                        "synthetic": group["synthetic"], **{key: row["statistics"][key] for key in (
                            "same_top_token_pct", "same_top_token_pct_uncertainty", "kld_mean", "kld_mean_uncertainty", "kld_median", "kld_p99")},
                        "reference_against_itself": {key: floor[key] for key in ("same_top_token_pct", "kld_mean")} if floor else None})
    return unused


# The report ----------------------------------------------------------------------------------------------

def build_report(reference_paths: Sequence[Any], variant_paths: Sequence[Sequence[Any]], divergence_files: Sequence[Any] = (),
                 margin: Optional[float] = None) -> Dict[str, Any]:
    drafted = draft_rules()
    margin, alpha = drafted["margin"] if margin is None else margin, drafted["alpha"]
    if not 0 < margin < 0.5:
        raise EffectsError("--margin is the loss you accept, as a fraction: 0.03 for 3 points")
    reference = read_setup(reference_paths, "the reference")
    variants = [one_variant(reference, read_setup(paths, "a variant"), margin, alpha, drafted["cut_off_share"]) for paths in variant_paths]
    unused = token_level(divergence_files, reference, variants)
    judged_ones = [one for one in variants if one["pooled"]]
    notes = []
    if not any(one["result"]["kind"] == "loss" for one in variants) and any(one["result"]["kind"] == "no_loss_shown" for one in variants):
        notes.append("No variant here shows a loss. The draft index rules count \"no loss\" only beside a control that does show one: a very low-bit file of the same model.")
    if len(judged_ones) > 1:  # the draft rules split the error rate over all planned claims
        split = paired.family_alpha(len(judged_ones), alpha)
        for one in judged_ones:
            changes = one["pooled"]["_changes"]
            again = said(judged(changes.count(1), changes.count(-1), len(changes), margin, split), margin, split,
                         ["the reply limit"] if one["pooled"]["depends_on_reply_limit"] else [], on=" and ".join(one["pooled"]["benchmarks"]))
            one["pooled"]["with_error_rate_split"] = {"alpha": split, "variants": len(judged_ones), **{key: again[key] for key in ("kind", "words")}}
            if again["kind"] != one["result"]["kind"]:
                one["notes"].append("With the error rate split over the %d variants of this report, as the draft index rules ask for planned claims, the result would be: %s." % (
                    len(judged_ones), again["words"]))
        notes.append("Each interval is 95%% for its own variant. Split over %d variants, as the draft index rules ask, each would be %.1f%%; a variant's notes say where "
                     "that changes its result." % (len(judged_ones), 100 * (1 - split)))
    for one in variants:
        if one["pooled"]:
            del one["pooled"]["_changes"]
    protocols = sorted({row["protocol"] for one in variants for row in one["benchmarks"]})
    return {"version": VERSION, "experimental": True, "publishable": False, "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "margin": margin, "margin_source": "the draft index rules, margins.same_checkpoint" if margin == drafted["margin"] else "given with --margin",
            "alpha": alpha, "protocols": protocols,
            "reference": {"label": reference["label"], "sha256": reference["sha256"], kv_cache.FIELD: reference[kv_cache.FIELD],
                          "panels": {panel: {"state": run["state"], "folder": str(run["folder"])} for panel, run in reference["runs"].items()}},
            "variants": variants, "token_level_not_used": unused, "notes": notes,
            "statistics": {"interval": "Tango's score interval for a paired difference of right-or-wrong answers (paired_difference.compare), 95%",
                           "exact_check": "exact_margin: a loss, a gain or a statement about the tolerated loss counts only if its exact p-value is at most alpha / 2",
                           "pooled": POOLED, "scope": SCOPE, "token_level": NOT_QUALITY, "cut_off_replies": "every result is worked out as graded, with cut-off replies counted as lost, and counted as won"}}


def _mode(protocols: Sequence[str]) -> str:
    modes = {**{name: one["label"] for name, one in rules.load_spec()["modes"].items()}, "default_v1": "no thinking switch sent, the makers' sampler"}
    return "; ".join("%s (%s)" % (modes.get(name, name), name) for name in protocols) or "no pair was compared"


def _digest(sha256: Optional[str]) -> str:
    return "sha256 %s..." % sha256[:16] if sha256 else "file not recorded"


def _what(variant: Mapping[str, Any]) -> str:
    maker = (variant.get("source") or {}).get("provider")
    return ("the same file with %s" % cache_words(variant[kv_cache.FIELD]) if variant["differs_in"] == kv_cache.FIELD else "another file, %s" % _digest(variant["sha256"])) + (
        ", quant by %s" % maker if maker else "")


def _numbers(found: Mapping[str, Any]) -> str:
    return " / ".join("more than 20,000" if count is None else format(count, ",") for count in found.values())


def caveat_lines(row: Mapping[str, Any]) -> List[str]:
    """What stands beside a benchmark's result without taking it away, one line for each side. Nothing for a benchmark without a result."""
    if row["state"] != "compared":
        return []
    lines = []
    for side in ("reference", "variant"):
        told = [one["words"] for one in row.get("caveats") or [] if one["side"] == side]
        if told:
            lines.append("beside the result, the %s: %s" % (side, "; ".join(told)))
    if any(one["caveat"] == pair.CUT_OFF for one in row.get("caveats") or []) and not row["depends_on_reply_limit"]:
        lines.append("counted as graded, with every cut-off reply counted as lost, and with every one counted as won, the answer is the same")
    return lines


def text_report(result: Mapping[str, Any]) -> str:
    reference = result["reference"]
    lines = ["InferGrade setup effects (experimental)", "",
             "What another setup of a model loses against a reference setup of the same model, on the same questions.", SCOPE, "",
             "Reference   %s%s  (%s%s)" % (reference["label"], cache_words(reference[kv_cache.FIELD], ", "), _digest(reference["sha256"]),
                                          ", quant by %s" % reference["source"]["provider"] if (reference.get("source") or {}).get("provider") else ""),
             *([setup_effects_html.other_providers([reference, *result["variants"]])] if setup_effects_html.other_providers([reference, *result["variants"]]) else []),
             "Mode        %s" % _mode(result["protocols"]),
             "Tolerated   a loss of %g points (%s)" % (100 * result["margin"], result["margin_source"]), ""]
    for variant in result["variants"]:
        pool = variant["pooled"]
        lines.append("%s  (%s)" % (variant["label"], _what(variant)))
        lines.append("  RESULT   Against the reference: %s." % variant["result"]["words"])
        if variant["benchmarks"]:
            lines += ["", "  %-18s %9s %10s %8s %11s %15s %11s %11s %10s %8s  %s" % (
                "benchmark", "questions", "reference", "variant", "difference", "95% interval", "both right", "both wrong", "only ref.", "only var.", "result")]
        several = bool(pool) and len(pool["benchmarks"]) > 1  # a pool of one benchmark is that benchmark's row again
        for row in variant["benchmarks"] + ([{**pool, "name": "all, pooled"}] if several else []):
            counts = row["counts"] or dict.fromkeys(("both_right", "both_wrong", "only_reference_right", "only_variant_right"), "-")
            lines.append("  %-18s %9s %9.1f%% %7.1f%% %+11.1f %15s %11s %11s %10s %8s  %s" % (
                row["name"], format(row["questions"], ","), 100 * row["score"]["reference"], 100 * row["score"]["variant"], row["difference_points"],
                "%+.1f to %+.1f" % tuple(row["interval_points"]) if row["interval_points"] else "none",
                counts["both_right"], counts["both_wrong"], counts["only_reference_right"], counts["only_variant_right"], row["result"]["short"]))
        if variant["benchmarks"]:
            lines += ["  Differences are the variant minus the reference, in points. \"Only ref.\" counts questions that only the reference got right."]
        if pool:
            more = pool["more_questions"]
            lines += (["  " + POOLED] if several else []) + ["",
                      "  More questions   %d of %s answers differ (%.1f%%). To tell a loss of 1, 2 or 5 points from none at that rate takes about %s questions drawn at" % (
                          more["answers_that_differ"], format(pool["questions"], ","), 100 * more["share"], _numbers(more["drawn_at_random"])),
                      "                   random from a large pool, and about %s for a fixed set of questions. Both are estimates, for four chances in five." % _numbers(more["fixed_set"])]
        for one in variant["token_level"]:
            floor = one["reference_against_itself"]
            lines += ["  Token level      The same next token first as the reference on %.1f%% of %s tokens (+/- %.1f). Mean KL divergence %.3f nats per token.%s%s" % (
                one["same_top_token_pct"], format(one["tokens"], ","), one["same_top_token_pct_uncertainty"], one["kld_mean"],
                " The reference against itself: %.1f%%." % floor["same_top_token_pct"] if floor else " The reference was not measured against itself, so the floor of this measure is not shown.",
                " Invented values, not a measurement." if one["synthetic"] else ""),
                      "                   " + NOT_QUALITY]
        for one in variant["not_compared"]:
            lines.append("  Not compared     %s: %s" % (one["panel"], one["reason"]))
        for row in variant["benchmarks"]:
            if row["state"] == "withheld" or row["depends_on_reply_limit"]:
                lines.append("  %-16s %s" % (row["name"], row["result"]["words"]))
            lines += ["  %-16s %s" % (row["name"], line) for line in row["beside_the_result"]]
            if row.get("index_role") == "diagnostic":
                lines.append("  %-16s a diagnostic in the index, never counted" % row["name"])
        lines += ["  Read first       %s" % note for note in variant["notes"]] + [""]
    lines += ["Read first: %s" % note for note in result["notes"]]
    lines += ["Token-level record not used: %s (%s)" % (one["file"], one["reason"]) for one in result["token_level_not_used"]]
    lines += ["", "An interval covers the choice of questions, not what a whole run shares, such as a busy machine.", ""]
    return "\n".join(lines)


def write_report(output: Path, result: Mapping[str, Any]) -> None:
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(str(output / "effects-report.json"), dict(result))
    (output / "effects-report.txt").write_text(text_report(result), encoding="utf-8")
    (output / "effects-report.html").write_text(setup_effects_html.page(result), encoding="utf-8")


def report(args: argparse.Namespace) -> int:
    result = build_report(args.reference, args.variant, args.divergence or (), args.margin)
    print(text_report(result))
    if args.output:
        write_report(Path(args.output).resolve(), result)
        print(Path(args.output).resolve() / "effects-report.html")
    return 0 if any(one["pooled"] or one["benchmarks"] for one in result["variants"]) else 2


# Asking the questions --------------------------------------------------------------------------------------

def label_of(path: Path) -> str:
    """A short name from the file's name, as the index run makes one."""
    return re.sub(r"[^a-z0-9._-]+", "-", path.stem.lower()).strip("-.")[:64]


def cache_types(word: str) -> Dict[str, str]:
    """`q8_0` for both sides of the cache, or `q8_0/q4_0` for K and V."""
    k, _, v = word.partition("/")
    types = {"k": k, "v": v or k}
    problem = kv_cache.request_problem(types)
    if problem:
        raise EffectsError("--kv-cache takes one type for both sides, or K/V. %s" % problem.replace("server.kv_cache must name k and v, each one", "Each is one"))
    return types


def setups_of(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """The reference, then every variant: another file, or the reference's file with other KV cache types."""
    files = [Path(name).expanduser().resolve() for name in [args.reference, *(args.variant or [])]]
    for path in files:
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise EffectsError("%s is not a GGUF file" % path)
    named_cache = bool(args.kv_cache)
    # A setup that names its cache types can only be compared with one that names them too, so with a cache variant every setup names them.
    plain = {"k": DEFAULT_CACHE, "v": DEFAULT_CACHE} if named_cache else None
    setups = [{"name": args.reference_label or label_of(files[0]), "path": str(files[0]), kv_cache.FIELD: plain}]
    setups += [{"name": label_of(path), "path": str(path), kv_cache.FIELD: plain} for path in files[1:]]
    for word in args.kv_cache or []:
        types = cache_types(word)
        if types == plain:
            raise EffectsError("--kv-cache %s is what the reference runs with" % word)
        setups.append({"name": "%s-kv-%s" % (setups[0]["name"][:40], "-".join(dict.fromkeys(types.values()))), "path": str(files[0]), kv_cache.FIELD: types})
    if len(setups) < 2:
        raise EffectsError("give at least one variant: --variant FILE or --kv-cache TYPE")
    names = [one["name"] for one in setups]
    for one in setups:
        if not lane._LABEL.fullmatch(one["name"]) or names.count(one["name"]) > 1:
            raise EffectsError("%s is not a usable name for one setup; rename the file, or give --reference-label" % one["name"])
    for one in setups[1:]:
        if one["path"] != setups[0]["path"]:  # before anything is fetched or asked
            problem = other_model({"label": setups[0]["name"]}, {"label": one["name"]}) or other_file(files[0], Path(one["path"]))
            if problem:
                raise EffectsError("%s is not asked: %s" % (one["name"], problem))
    return setups


def sources_from(words: Sequence[str], names: Sequence[str]) -> Dict[str, Dict[str, str]]:
    """`--source NAME=owner/repo`, for each setup whose file's Hugging Face repository the caller knows: {name: {repository, provider}}."""
    found = {}
    for word in words:
        name, _, repository = word.partition("=")
        if name not in names or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", repository):
            raise EffectsError("--source takes NAME=owner/repo, with NAME one of: %s" % ", ".join(names))
        found[name] = {"repository": repository, "provider": repository.split("/")[0]}
    return found


def request_for(panel: str, setup: Mapping[str, Any], found: Mapping[str, str], kind: str, slots: int, reply: int, hours: float) -> Dict[str, Any]:
    """The index run's request for this panel, in the mode for comparing setups: no sampler, no seed, thinking off."""
    component = component_of(lane.load_panel(panel)["benchmark"])
    greedy = {"label": setup["name"], "sampler": {"settings": {"temperature": 0.0}}}  # so that the index's request names no seed
    request = index.request_for(component, panel, greedy, {**found, "model": setup["path"], "model_sha256": setup["sha256"]}, kind, slots, lane.SEED, reply, hours)
    request["protocol"] = PROTOCOL
    del request["sampler"]
    if setup[kv_cache.FIELD]:
        request["server"][kv_cache.FIELD] = dict(setup[kv_cache.FIELD])
    lane.validate_request(request, cache_types=True)
    return request


def run(args: argparse.Namespace) -> int:
    def say(text: str) -> None:
        print(text, flush=True)

    panels = [name.strip() for name in args.panels.split(",") if name.strip()]
    for panel in panels:
        if not component_of(lane.load_panel(panel)["benchmark"]):
            raise EffectsError("%s is not a benchmark the index run has settings for" % panel)
    if not 64 <= args.reply_limit <= 65536:
        raise EffectsError("--reply-limit is a number of tokens from 64 to 65536")
    setups, kind = setups_of(args), index.accelerator()
    slots = args.slots or index.default_slots(kind, {"path": setups[0]["path"]})
    cards = ",".join(sorted(set((args.cards or "0").replace(" ", "").split(",")))) if kind == "cuda" else None
    output = Path(args.output or "effects-runs/%s" % setups[0]["name"]).resolve()
    files = Path(args.files).resolve() if args.files else output.parent / "files"
    index.refuse_another_server(output, kind, args.server_binary, "effects-run.json")
    output.mkdir(parents=True, exist_ok=True)
    say("setup effects: %s against %s, %d panels, %s -> %s" % (", ".join(one["name"] for one in setups[1:]), setups[0]["name"], len(panels), kind, output))
    cache = index.cache_for(cards, False)
    unprepared = index.prepare({component_of(lane.load_panel(panel)["benchmark"]): panel for panel in panels}, say, cache)
    if unprepared:
        raise EffectsError("; ".join("%s %s" % (name, why) for name, why in unprepared.items()))
    files.mkdir(parents=True, exist_ok=True)
    with file_lock(files / ".fetch.lock", blocking=True):
        found = index.server_files(files, kind, args.server_binary, say)
    for one in setups:
        one["sha256"] = next((other["sha256"] for other in setups if other["path"] == one["path"] and "sha256" in other), None) or index.model_file({"path": one["path"]}, files, say)[1]
    for one in setups[1:]:
        if one["sha256"] == setups[0]["sha256"] and one[kv_cache.FIELD] == setups[0][kv_cache.FIELD]:
            raise EffectsError("%s is the reference's own file with the reference's settings" % one["name"])
    setup = {"reference": setups[0]["name"], "reference_sha256": setups[0]["sha256"], "protocol": PROTOCOL, "reply_limit": args.reply_limit, "slots": slots, "cards": cards,
             "hours": args.hours, "server_sha256": found["server_sha256"], **index.libraries_in(found), "runtime": found["runtime"], "names_cache_types": bool(args.kv_cache), "panels": panels,
             "setups": {one["name"]: {"sha256": one["sha256"], kv_cache.FIELD: one[kv_cache.FIELD]} for one in setups}, "commit": index.commit()}
    sizes = {one["name"]: Path(one["path"]).stat().st_size for one in setups}  # what a smaller file saves: the trade a reader is making
    # Who made each file, where the caller says so: `--source model-q4_k_m=owner/repo`. A local file names no repository itself, and its name is no evidence.
    setup["sources"] = sources_from(args.source or [], [one["name"] for one in setups])
    saved = output / "effects-run.json"
    notes: Dict[str, Dict[str, Any]] = {}
    if saved.is_file():
        record = json.loads(saved.read_text(encoding="utf-8"))
        before, notes = record["setup"], record.get("notes", {})
        changed = [key.replace("_", " ") for key in ("reference", "reference_sha256", "reply_limit", "slots", "cards", "hours", "server_sha256", "names_cache_types")
                   if before.get(key) != setup[key]]
        changed += ["the file or cache of %s" % name for name, one in setup["setups"].items() if before["setups"].get(name) not in (None, one)]
        other = index.another_server([before], found)
        changed += ["llama-server"] if other and not any(name.startswith("server") for name in changed) else []
        if changed:
            raise EffectsError("%s holds a run with another setup (%s). Choose another --output, or the same options as before%s" % (output, ", ".join(changed), ". " + other if other else ""))
        setup["runtime"] = before.get("runtime", setup["runtime"])  # the name that the folder has for this very server
        setup["panels"] = list(dict.fromkeys([*before["panels"], *panels]))
        setup["sources"] = {**(before.get("sources") or {}), **setup["sources"]}  # no part of what makes a folder the same setup: the files' sha256 are
        setup["setups"] = {**before["setups"], **setup["setups"]}
    write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
    count, code = 0, 0
    for one in setups:
        for panel in panels:
            count += 1
            say("[%d of %d] %s, %s" % (count, len(setups) * len(panels), one["name"], panel))
            folder = output / "runs" / one["name"] / panel
            note = index.run_component(folder, request_for(panel, one, found, kind, slots, args.reply_limit, args.hours), cards, say, cache, clear=index.not_watched)
            notes.setdefault(one["name"], {})[panel] = note
            write_json_atomic(str(saved), {"version": VERSION, "setup": setup, "notes": notes})
            if note.get("outcome") in ("interrupted", "killed"):
                say("stopped. The same command continues.")
                return 3
            if note.get("gave_up"):
                say("the machine stayed busy, so the run ends here. The same command continues it later.")
                return 2
            if note.get("problem") or note.get("outcome") != "finished":
                say("   no finished run: %s" % (note.get("problem") or note.get("outcome")))
                code = 2
            elif note.get("regrade") != "matches":
                failed = lane.failed_regrade(folder, json.loads((folder / "report.json").read_text(encoding="utf-8"))) or {}
                if note.get("regrade") == "differs" or failed.get("kind") == lane.REGRADE_CONTRADICTED:  # the grades themselves are in doubt
                    say("   the offline regrade %s, so this run cannot be compared" % note["regrade"])
                    code = 2
                else:
                    say("   the offline regrade %s. The run is compared, and the report says so beside its result" % (note.get("regrade") or "did not run"))
    asked = [one for one in setups if (output / "runs" / one["name"]).is_dir() and any(_is_run(child) for child in (output / "runs" / one["name"]).iterdir())]
    if setups[0] not in asked or len(asked) < 2:
        raise EffectsError("there is no run to compare yet; see the lines above")
    result = build_report([output / "runs" / setups[0]["name"]], [[output / "runs" / one["name"]] for one in asked[1:]], args.divergence or (), args.margin)
    for one in (result["reference"], *result["variants"]):
        one["file_bytes"] = sizes.get(one["label"])
        if one["label"] in setup["sources"]:
            one["source"] = setup["sources"][one["label"]]
    write_report(output, result)
    say("")
    say(text_report(result))
    say(str(output / "effects-report.html"))
    return code if all(one["pooled"] for one in result["variants"]) and len(asked) == len(setups) else 2


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    shown = commands.add_parser("report", help="From finished runs of the public benchmark lane. Asks no model.")
    shown.add_argument("--reference", required=True, nargs="+", metavar="FOLDER", help="The reference setup's runs: a folder that holds one run folder for each panel, or the run folders.")
    shown.add_argument("--variant", required=True, nargs="+", action="append", metavar="FOLDER", help="The same for one variant. Repeat for each variant.")
    asked = commands.add_parser("run", help="Ask a reference file and its variants the same panels, then report.")
    asked.add_argument("--reference", required=True, metavar="GGUF", help="The file every variant is measured against: the highest precision you have.")
    asked.add_argument("--variant", action="append", metavar="GGUF", help="Another file of the same model. Repeat for each.")
    asked.add_argument("--kv-cache", action="append", metavar="TYPE", help="The reference's file with this KV cache precision: %s, or K/V such as q8_0/q4_0. Repeat for each." % ", ".join(kv_cache.BITS))
    asked.add_argument("--reference-label", help="A short name for the reference in reports. Default: from its file name.")
    asked.add_argument("--panels", default=",".join(PANELS), help="Comma-separated panels of the lane. Default: %(default)s")
    asked.add_argument("--output", help="Folder of this run. Default: effects-runs/<reference>")
    asked.add_argument("--files", help="Folder for the pinned server. Default: beside the run folder.")
    asked.add_argument("--reply-limit", type=int, default=REPLY_LIMIT, metavar="TOKENS", help="The most tokens of one reply, for every setup. Default %(default)s.")
    asked.add_argument("--slots", type=int, choices=range(1, 17), metavar="1-16", help="Questions asked at once. Default as in the index run.")
    asked.add_argument("--hours", type=float, default=2.0, help="Most hours for one panel of one setup. Default 2.")
    asked.add_argument("--cards", help="NVIDIA cards to use, such as 0 or 0,1. Default 0.")
    asked.add_argument("--server-binary", help="A llama-server to use in place of the pinned one.")
    asked.add_argument("--source", action="append", metavar="NAME=OWNER/REPO", help="The Hugging Face repository a setup's file is from, so that the report can say who made "
                       "the quantization. NAME is the setup's name in the report. Repeat for each file.")
    for sub in (shown, asked):
        sub.add_argument("--divergence", nargs="+", metavar="RECORD", help="Records written by `python -m infergrade.quant_divergence compare` against the reference file.")
        sub.add_argument("--margin", type=float, help="The loss you accept, as a fraction. Default: 0.03, from the draft index rules.")
    shown.add_argument("--output", help="Also write effects-report.json, .txt and .html into this folder.")
    args = parser.parse_args(argv)
    try:
        return {"report": report, "run": run}[args.command](args)
    except (EffectsError, index.IndexError_, lane.HarnessError, index.packet.PacketError, rules.RuleError) as error:
        print("setup effects: %s" % error, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("stopped. The same command continues.", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
