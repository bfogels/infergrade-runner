"""One self-contained HTML page for a setup effects report: no script, no network, light and dark.

`page(result)` takes what `setup_effects.build_report` returns. Every number on the page is in that result; nothing is
computed here but positions. The style is the capability index page's. Each mark carries its value as a tooltip, and
the table under each chart holds every figure again.
"""

from __future__ import annotations

from html import escape
import math
from typing import Any, List, Mapping, Sequence

from capability_index_html import STYLE

MORE_STYLE = """
.result { font-size:17px; font-weight:600; margin:0 0 4px; }
.rows.effects { grid-template-columns:minmax(110px, 170px) minmax(0, 1fr) 150px; }
table.effects td.words, table.effects th.words { min-width:210px; }
"""


def _reach(variants: Sequence[Mapping[str, Any]], margin_points: float) -> float:
    """Half the width of the scale, in points: enough for every interval and the tolerated loss, on a round number."""
    ends = [abs(end) for variant in variants for row in _rows(variant) for end in (row["interval_points"] or [row["difference_points"]])]
    return max(5.0, 5.0 * math.ceil(max([margin_points, *ends]) * 1.05 / 5.0))


def _rows(variant: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    return list(variant["benchmarks"]) + ([{**variant["pooled"], "name": "All, pooled"}] if variant["pooled"] else [])


def _mark(row: Mapping[str, Any], reach: float, margin_points: float) -> str:
    """One difference on a scale of points with zero in the middle: a dot, its 95% interval as a line, and the tolerated loss as a dashed tick."""
    width, height, mid = 600.0, 30.0, 15.0

    def x(points: float) -> float:
        return width / 2 + points / reach * width / 2

    parts = ['<svg viewBox="0 0 %d %d" role="img" aria-label="%s: %+.1f points%s">' % (
        width, height, escape(row["name"]), row["difference_points"], ", 95%% interval %+.1f to %+.1f" % tuple(row["interval_points"]) if row["interval_points"] else ""),
        '<line x1="0" y1="%g" x2="%g" y2="%g" stroke="var(--grid)"/>' % (height - 1, width, height - 1),
        '<line x1="%g" y1="2" x2="%g" y2="%g" stroke="var(--axis)"><title>No difference</title></line>' % (x(0), x(0), height - 1),
        '<line x1="%g" y1="2" x2="%g" y2="%g" stroke="var(--ink-2)" stroke-width="1.5" stroke-dasharray="4 3"><title>The tolerated loss: %g points</title></line>' % (
            x(-margin_points), x(-margin_points), height - 1, margin_points)]
    if row["interval_points"]:
        low, high = row["interval_points"]
        parts.append('<g stroke="var(--ink)" stroke-width="1.5"><line x1="%g" y1="%g" x2="%g" y2="%g"/><line x1="%g" y1="%g" x2="%g" y2="%g"/>'
                     '<line x1="%g" y1="%g" x2="%g" y2="%g"/><title>95%% interval: %+.1f to %+.1f points</title></g>' % (
                         x(low), mid, x(high), mid, x(low), mid - 4, x(low), mid + 4, x(high), mid - 4, x(high), mid + 4, low, high))
    parts.append('<circle cx="%g" cy="%g" r="5" fill="var(--series)" stroke="var(--surface)" stroke-width="2"><title>%s: %+.1f points</title></circle>' % (
        x(row["difference_points"]), mid, escape(row["name"]), row["difference_points"]))
    return "".join(parts) + "</svg>"


def _axis(reach: float) -> str:
    ticks = (-reach, -reach / 2, 0.0, reach / 2, reach)
    return '<div></div><div><svg viewBox="0 0 600 14" role="presentation">%s</svg></div><div></div>' % "".join(
        '<text x="%g" y="11" text-anchor="%s">%+g</text>' % (300 + tick / reach * 300, "start" if tick == -reach else "end" if tick == reach else "middle", tick) for tick in ticks)


def _count(value: Any) -> str:
    return "-" if value is None else format(value, ",")


def _needed(found: Mapping[str, Any]) -> str:
    return " / ".join("more than 20,000" if count is None else format(count, ",") for count in found.values())


def page(result: Mapping[str, Any]) -> str:
    reference, margin_points = result["reference"], 100 * result["margin"]
    reach = _reach(result["variants"], margin_points)
    cache = reference.get("kv_cache")
    out: List[str] = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
                      '<title>Setup effects: %s</title><style>%s%s</style></head><body class="viz-root"><div class="wrap">' % (escape(reference["label"]), STYLE, MORE_STYLE),
                      "<h1>Setup effects against %s</h1>" % escape(reference["label"]),
                      '<p class="sub">InferGrade, experimental · what another setup of the same model loses on the same questions · %s%s · tolerated loss %g points · written %s</p>' % (
                          escape(", ".join(result["protocols"]) or "no pair compared"), escape(" · reference with a %s K and a %s V cache" % (cache["k"], cache["v"])) if cache else "",
                          margin_points, escape(result["written"]))]
    for variant in result["variants"]:
        pool = variant["pooled"]
        what = ("the same file with a %s K and a %s V cache" % (variant["kv_cache"]["k"], variant["kv_cache"]["v"]) if variant["differs_in"] == "kv_cache"
                else "another file, sha256 %s..." % variant["sha256"][:16] if variant["sha256"] else "another file, not recorded which")
        out.append('<section class="card"><h2>%s <span class="note">%s</span></h2><p class="result">%s</p><p class="note" style="color:var(--ink);margin:0 0 14px">Against the reference: %s.</p>' % (
            escape(variant["label"]), escape(what), escape(variant["result"]["short"][:1].upper() + variant["result"]["short"][1:]), escape(variant["result"]["words"])))
        rows = _rows(variant)
        if rows:
            out.append('<div class="rows effects">')
            for row in rows:
                out.append('<div class="name">%s<div class="meta">%s questions</div></div><div>%s</div><div class="figure">%+.1f<div class="meta">%s</div></div>' % (
                    escape(row["name"]), _count(row["questions"]), _mark(row, reach, margin_points), row["difference_points"],
                    "%+.1f to %+.1f" % tuple(row["interval_points"]) if row["interval_points"] else "no interval"))
            out.append(_axis(reach) + '</div><p class="note">Points, the variant minus the reference: left of the middle the variant is worse. The line through each dot is the 95%% '
                       "interval. The dashed tick is the tolerated loss of %g points.%s</p>" % (margin_points, " " + escape(result["statistics"]["pooled"]) if pool else ""))
            out.append('<div class="scroll"><table class="effects"><thead><tr><th>Benchmark</th><th>Questions</th><th>Reference</th><th>Variant</th><th>Difference</th><th>95% interval</th>'
                       '<th>Both right</th><th>Both wrong</th><th>Only reference</th><th>Only variant</th><th>Cut off in either</th><th class="words">Result</th></tr></thead><tbody>')
            for row in rows:
                counts = row["counts"] or {}
                out.append('<tr><td>%s</td><td>%s</td><td>%.1f%%</td><td>%.1f%%</td><td>%+.1f</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class="words">%s</td></tr>' % (
                    escape(row["name"]), _count(row["questions"]), 100 * row["score"]["reference"], 100 * row["score"]["variant"], row["difference_points"],
                    "%+.1f to %+.1f" % tuple(row["interval_points"]) if row["interval_points"] else "-", _count(counts.get("both_right")), _count(counts.get("both_wrong")),
                    _count(counts.get("only_reference_right")), _count(counts.get("only_variant_right")), _count(row["cut_off_in_either"]), escape(row["result"]["short"])))
            out.append("</tbody></table></div>")
        if pool:
            more = pool["more_questions"]
            out.append('<p class="note">%d of %s answers differ (%.1f%%). To tell a loss of 1, 2 or 5 points from none at that rate takes about %s questions drawn at random from a '
                       "large pool, and about %s for a fixed set of questions. Both are estimates, for four chances in five.</p>" % (
                           more["answers_that_differ"], _count(pool["questions"]), 100 * more["share"], _needed(more["drawn_at_random"]), _needed(more["fixed_set"])))
        for one in variant["token_level"]:
            floor = one["reference_against_itself"]
            out.append('<div class="tiles" style="margin-top:14px"><div class="tile"><div class="label">Same next token first as the reference</div><div class="value">%.1f%%</div>'
                       '<div class="label">of %s tokens, ± %.1f%s</div></div><div class="tile"><div class="label">Mean KL divergence</div><div class="value">%.3f</div>'
                       '<div class="label">nats per token, ± %.3f</div></div></div><p class="note">%s%s</p>' % (
                           one["same_top_token_pct"], _count(one["tokens"]), one["same_top_token_pct_uncertainty"],
                           " · the reference against itself: %.1f%%" % floor["same_top_token_pct"] if floor else " · the reference was not measured against itself",
                           one["kld_mean"], one["kld_mean_uncertainty"], escape(result["statistics"]["token_level"]), " Invented values, not a measurement." if one["synthetic"] else ""))
        noted = ["Not compared, %s: %s" % (one["panel"], one["reason"]) for one in variant["not_compared"]] + list(variant["notes"])
        noted += ["%s: %s" % (row["name"], row["result"]["words"]) for row in variant["benchmarks"] if row["state"] == "withheld" or row["depends_on_reply_limit"]]
        noted += ["%s, %s" % (row["name"], line) for row in variant["benchmarks"] for line in row.get("beside_the_result") or []]  # caveats: the result stands
        out += ['<div class="flag">%s</div>' % escape(line) for line in noted]
        out.append("</section>")
    if result["notes"] or result["token_level_not_used"]:
        out.append('<section class="card"><h2>Read first</h2>')
        out += ['<div class="flag">%s</div>' % escape(note) for note in result["notes"]]
        out += ['<div class="flag">Token-level record not used: %s (%s)</div>' % (escape(one["file"]), escape(one["reason"])) for one in result["token_level_not_used"]]
        out.append("</section>")
    out.append('<p class="note">%s An interval treats the questions as a random draw from questions like them. It covers the choice of questions, not what a whole run '
               "shares. Reference file sha256 %s.</p></div></body></html>" % (escape(result["statistics"]["scope"]), escape(reference["sha256"] or "not recorded")))
    return "\n".join(out)
