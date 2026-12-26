"""One self-contained HTML page for a setup effects report: no script, no network, light and dark.

`page(result)` takes what `setup_effects.build_report` returns. Every number on the page is in that result; nothing is
computed here but positions. The style is the capability index page's stylesheet.

The page is one chart: the reference is the line in the middle, each benchmark is a group, and each variant is a row in it,
so a ladder of quantizations is read downwards in one place. Over the chart stands what each variant's result is and what it
rests on, by name and number of questions. The figures of each variant, and what its notes say, are closed sections below.
"""

from __future__ import annotations

from html import escape
import math
import re
from typing import Any, List, Mapping, Sequence

from capability_index_html import MISSING, TAIL, closed, day, head, how_to_read, minus, notes, other_providers, provider_of, sentence

GIB = 1024 ** 3
# How the questions were asked, in words. The report keeps the mode's own name.
MODES = {"paired_v1": "thinking off, greedy decoding", "reference_v1": "thinking on, the makers' sampler", "default_v1": "no thinking switch sent, the makers' sampler"}
DIAGNOSTIC = "a diagnostic in the index, never counted"


def _several(variant: Mapping[str, Any]) -> bool:
    """Whether a variant's pool holds more than one benchmark. A pool of one is that benchmark's row again, and is not drawn twice."""
    return bool(variant["pooled"]) and len(variant["pooled"]["benchmarks"]) > 1


def _rows(variant: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    return list(variant["benchmarks"]) + ([{**variant["pooled"], "name": "All, pooled"}] if _several(variant) else [])


def _reach(variants: Sequence[Mapping[str, Any]], margin_points: float) -> float:
    """Half the width of the scale, in points: enough for every interval and the tolerated loss, on a round number."""
    ends = [abs(end) for variant in variants for row in _rows(variant) for end in (row["interval_points"] or [row["difference_points"]])]
    return max(5.0, 5.0 * math.ceil(max([margin_points, *ends]) * 1.05 / 5.0))


def _mark(row: Mapping[str, Any], reach: float, margin_points: float) -> str:
    """One difference on a scale of points with zero in the middle: a dot, its 95% interval as a line, and the tolerated loss as a dashed tick."""
    width, height, mid = 600.0, 30.0, 15.0

    def x(points: float) -> float:
        return width / 2 + points / reach * width / 2

    parts = ['<svg class="ci-bar" viewBox="0 0 %d %d" role="img" aria-label="%s: %s points%s">' % (
        width, height, escape(row["name"]), minus("%+.1f" % row["difference_points"]),
        minus(", 95%% interval %+.1f to %+.1f" % tuple(row["interval_points"])) if row["interval_points"] else ""),
        '<line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--line)"/>' % (height - 1, width, height - 1),
        '<line x1="%g" y1="2" x2="%g" y2="%g" stroke="var(--line2)" stroke-width="1.5"><title>The reference: no difference</title></line>' % (x(0), x(0), height - 1),
        '<line x1="%g" y1="2" x2="%g" y2="%g" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="4 3"><title>The tolerated loss: %g points</title></line>' % (
            x(-margin_points), x(-margin_points), height - 1, margin_points)]
    if row["interval_points"]:
        low, high = row["interval_points"]
        parts.append('<g stroke="var(--text)" stroke-width="1.5" stroke-linecap="round"><line x1="%g" y1="%g" x2="%g" y2="%g"/><line x1="%g" y1="%g" x2="%g" y2="%g"/>'
                     '<line x1="%g" y1="%g" x2="%g" y2="%g"/><title>95%% interval: %s points</title></g>' % (
                         x(low), mid, x(high), mid, x(low), mid - 4, x(low), mid + 4, x(high), mid - 4, x(high), mid + 4, minus("%+.1f to %+.1f" % (low, high))))
    parts.append('<circle cx="%g" cy="%g" r="5.5" fill="var(--series)" stroke="var(--surface)" stroke-width="2"><title>%s: %s points</title></circle>' % (
        x(row["difference_points"]), mid, escape(row["name"]), minus("%+.1f" % row["difference_points"])))
    return "".join(parts) + "</svg>"


def _axis(reach: float) -> str:
    ticks = (-reach, -reach / 2, 0.0, reach / 2, reach)
    return ('<div class="ci-row ci-axis-row"><div></div><div class="ci-plot"><div class="ci-axis" aria-hidden="true">%s</div></div><div></div></div>' % "".join(
        '<span style="left:%g%%">%s</span>' % (50 + 50 * tick / reach, "0" if tick == 0 else minus("%+g" % tick)) for tick in ticks))


def _count(value: Any) -> str:
    return MISSING if value is None else format(value, ",")


def _needed(found: Mapping[str, Any]) -> str:
    return " / ".join("more than 20,000" if count is None else format(count, ",") for count in found.values())


def _size(one: Mapping[str, Any]) -> str:
    return "%.1f GiB" % (one["file_bytes"] / GIB) if one.get("file_bytes") else ""


def _headline(variant: Mapping[str, Any]) -> str:
    """What a variant's result is, with the benchmark and the number of questions it rests on: "Loses 16.7 points on BFCL single-turn (120 questions)"."""
    short, pool = sentence(variant["result"]["short"]), variant["pooled"]
    if not pool:
        return short
    roles = {row["name"]: row.get("index_role") for row in variant["benchmarks"]}
    names = pool["benchmarks"]
    on = names[0] if len(names) == 1 else "%s and %s, pooled" % (", ".join(names[:-1]), names[-1])
    shown_only = bool(names) and all(roles.get(name) == "diagnostic" for name in names)
    return "%s on %s (%s questions%s)" % (short, on, _count(pool["questions"]), ", not counted in the index" if shown_only else "")


def _notes(variant: Mapping[str, Any]) -> List[str]:
    """What a variant's notes say beyond its own result, one fact an item."""
    # A benchmark without a result says why in its own line, with the counts. The variant's notes that only repeat those counts are left out.
    withheld = [row["name"] for row in variant["benchmarks"] if row["state"] == "withheld" or row["depends_on_reply_limit"]]
    noted: List[str] = []
    for row in variant["benchmarks"]:  # why there is no result, and what each way of counting cut-off replies would say: two facts, two items
        if row["name"] in withheld:
            noted += ["%s: %s" % (row["name"], part) for part in row["result"]["words"].split("; the answer changes with how they are counted: ", 1)[:1]]
            noted += ["%s, by how cut-off replies are counted: %s" % (row["name"], part) for part in row["result"]["words"].split("; the answer changes with how they are counted: ", 1)[1:]]
    noted += [note for note in variant["notes"] if not any(note.startswith("%s: " % name) and " were cut off" in note for name in withheld)]
    noted += ["Not compared, %s: %s" % (one["panel"], one["reason"]) for one in variant["not_compared"]]
    noted += ["%s, %s" % (row["name"], line) for row in variant["benchmarks"] for line in row.get("beside_the_result") or []]  # caveats: the result stands
    return noted


def _figures(variant: Mapping[str, Any], result: Mapping[str, Any], said_once: Sequence[str] = ()) -> str:
    """Every figure of one variant, and what its notes say: the closed part under the chart. Notes are a list, one fact an item.
    `said_once` are the notes that hold for every variant of the page, which are said in one place and not under each."""
    out, rows, pool = [], _rows(variant), variant["pooled"]
    if rows:
        out.append('<div class="scroll"><table><thead><tr><th>Benchmark</th><th>Questions</th><th>Reference</th><th>Variant</th><th>Difference</th><th>95% interval</th>'
                   '<th>Both right</th><th>Both wrong</th><th>Only reference</th><th>Only variant</th><th>Cut off in either</th><th class="words">Result</th></tr></thead><tbody>')
        for row in rows:
            counts = row["counts"] or {}
            out.append('<tr><td>%s</td><td>%s</td><td>%.1f%%</td><td>%.1f%%</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
                escape(row["name"]), _count(row["questions"]), 100 * row["score"]["reference"], 100 * row["score"]["variant"], minus("%+.1f" % row["difference_points"]),
                minus("%+.1f to %+.1f" % tuple(row["interval_points"])) if row["interval_points"] else MISSING, _count(counts.get("both_right")), _count(counts.get("both_wrong")),
                _count(counts.get("only_reference_right")), _count(counts.get("only_variant_right")), _count(row["cut_off_in_either"]), escape(sentence(row["result"]["short"]))))
        out.append("</tbody></table></div>")
    # The chart's label already says which benchmark the index only shows, so the sentence about it is not said again here.
    noted = ["Against the reference: %s" % minus(re.sub(r"\. The capability index shows .* never counts it$", "", variant["result"]["words"]))]
    if pool:
        more = pool["more_questions"]
        noted.append("%d of %s answers differ (%.1f%%). To tell a loss of 1 / 2 / 5 points from none takes %s questions drawn at random, or %s of a fixed set" % (
            more["answers_that_differ"], _count(pool["questions"]), 100 * more["share"], _needed(more["drawn_at_random"]), _needed(more["fixed_set"])))
    noted += [note for note in _notes(variant) if note not in said_once]
    out.append(notes(noted))
    for one in variant["token_level"]:
        floor = one["reference_against_itself"]
        out.append('<div class="ci-tiles"><div class="ci-tile"><p class="ci-label">Same next token first as the reference</p><p class="ci-tile-value">%.1f%%</p>'
                   '<p class="ci-label">of %s tokens, ± %.1f%s</p></div><div class="ci-tile"><p class="ci-label">Mean KL divergence</p><p class="ci-tile-value">%.3f</p>'
                   '<p class="ci-label">nats per token, ± %.3f</p></div></div><p class="note">%s%s</p>' % (
                       one["same_top_token_pct"], _count(one["tokens"]), one["same_top_token_pct_uncertainty"],
                       " · the reference against itself: %.1f%%" % floor["same_top_token_pct"] if floor else " · the reference was not measured against itself",
                       one["kld_mean"], one["kld_mean_uncertainty"], escape(result["statistics"]["token_level"]), " Invented values, not a measurement." if one["synthetic"] else ""))
    return "".join(out)


def _beside(one: Mapping[str, Any]) -> str:
    """What stands beside a file's name: what it weighs and who made it, where the report knows."""
    maker = provider_of(one)
    return " · ".join(part for part in (_size(one), "quant by %s" % maker if maker else "") if part)


def page(result: Mapping[str, Any]) -> str:
    reference, margin_points, variants = result["reference"], 100 * result["margin"], result["variants"]
    reach = _reach(variants, margin_points)
    cache = reference.get("kv_cache")
    out: List[str] = [head("Setup effects: %s" % reference["label"], "InferGrade setup effects · experimental", "Setup effects against %s" % reference["label"],
                           "What another setup of the same model loses on the same questions · %s%s · %s" % (
                               ", ".join(MODES.get(name, name) for name in result["protocols"]) or "no pair compared",
                               " · reference with a %s K and a %s V cache" % (cache["k"], cache["v"]) if cache else "", day(result["written"])))]
    # What each variant's result is, and what it rests on. Then every difference in one chart.
    out.append('<section class="card"><h2>Against the reference <span class="note">%s%s</span></h2><div class="rows wide">' % (
        escape(reference["label"]), " · %s" % escape(_beside(reference)) if _beside(reference) else ""))
    for variant in variants:
        what = ("the same file with a %s K and a %s V cache" % (variant["kv_cache"]["k"], variant["kv_cache"]["v"]) if variant["differs_in"] == "kv_cache"
                else "another file%s" % (" · %s" % _beside(variant) if _beside(variant) else ""))
        out.append('<div class="ci-group"><span>%s <span class="meta">%s</span></span></div><p class="result">%s</p>' % (escape(variant["label"]), escape(what), escape(_headline(variant))))
    out.append("</div>%s</section>" % ('<p class="note said">%s</p>' % other_providers([reference, *variants]) if other_providers([reference, *variants]) else ""))
    # One chart: a group for each benchmark, a row for each variant.
    groups: List[str] = list(dict.fromkeys(row["name"] for variant in variants for row in _rows(variant)))
    if groups:
        out.append('<section class="card"><h2>Every difference on one scale</h2><div class="rows wide">')
        for name in groups:
            found = [(variant, row) for variant in variants for row in _rows(variant) if row["name"] == name]
            asked = {row["questions"] for _, row in found}
            out.append('<div class="ci-group"><span>%s</span><span class="meta">%s%s</span></div>' % (
                escape(name), "%s questions" % _count(max(asked)) if len(asked) == 1 else "",
                " · %s" % DIAGNOSTIC if any(row.get("index_role") == "diagnostic" for _, row in found) else ""))
            for variant, row in found:
                out.append('<div class="ci-row"><div class="ci-name"><b>%s</b>%s</div><div class="ci-plot">%s</div><div class="ci-figure"><b>%s</b><span class="meta">%s</span>'
                           '<span class="mark">%s</span></div></div>' % (
                               escape(variant["label"]), '<span class="meta">%s</span>' % escape(_beside(variant)) if _beside(variant) else "",
                               _mark({**row, "name": "%s, %s" % (variant["label"], name)}, reach, margin_points), minus("%+.1f" % row["difference_points"]),
                               minus("%+.1f to %+.1f" % tuple(row["interval_points"])) if row["interval_points"] else "no interval", escape(sentence(row["result"]["short"]))))
        out.append(_axis(reach) + '</div><p class="note">Points, variant minus reference: left is worse. Dashed tick: the tolerated loss of %g points.</p></section>' % margin_points)
    every = [_notes(variant) for variant in variants]
    said_once = [note for note in every[0] if all(note in other for other in every)] if len(variants) > 1 else []
    if said_once:
        out.append(closed("Every variant", notes(said_once), "%d note%s that hold for all of them" % (len(said_once), "" if len(said_once) == 1 else "s")))
    for variant in variants:
        out.append(closed("%s: every figure" % variant["label"], _figures(variant, result, said_once), "counts and notes"))
    unused = ["Token-level record not used: %s (%s)" % (one["file"], one["reason"]) for one in result["token_level_not_used"]]
    out.append(how_to_read([
        *result["notes"], *unused,
        *([result["statistics"]["pooled"]] if any(_several(variant) for variant in variants) else []),
        "The line through each dot is its 95% interval. The solid line in the middle is the reference",
        result["statistics"]["scope"],
        "An interval covers the choice of questions, not what a whole run shares"]))
    out.append('<p class="note">Reference file sha256 <span class="mono">%s</span></p>%s' % (escape(reference["sha256"] or "not recorded"), TAIL))
    return "\n".join(out)
